"""Knowledge graph embedding + graph encoder modules.

Provides:
  - DistMult / TransE training (margin ranking), matching the original PrimeKGL recipe.
  - A GraphTransformer-style encoder over a patient-specific entity subgraph (our GraphLLM core).
  - Relational GCN (R-GCN) encoder as the "traditional" baseline the task asks to replace.
"""
from __future__ import annotations
import json, math, os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------- KGE models ----------------
class DistMult(nn.Module):
    def __init__(self,n_ent,n_rel,dim):
        super().__init__()
        self.ent=nn.Embedding(n_ent,dim); self.rel=nn.Embedding(n_rel,dim)
        nn.init.xavier_uniform_(self.ent.weight); nn.init.xavier_uniform_(self.rel.weight)
        self.crit=nn.MarginRankingLoss(margin=1.0)
    def score(self,h,r,t): return torch.sum(self.ent(h)*self.rel(r)*self.ent(t),dim=1)
    def loss(self,h,r,t):
        nt=torch.randint(0,self.ent.num_embeddings,(h.size(0),),device=h.device)
        return self.crit(self.score(h,r,t),self.score(h,r,nt),torch.ones(h.size(0),device=h.device))

class TransE(nn.Module):
    def __init__(self,n_ent,n_rel,dim):
        super().__init__()
        self.ent=nn.Embedding(n_ent,dim); self.rel=nn.Embedding(n_rel,dim)
        nn.init.xavier_uniform_(self.ent.weight); nn.init.uniform_(self.rel.weight,-6.0/np.sqrt(dim),6.0/np.sqrt(dim))
        self.crit=nn.MarginRankingLoss(margin=1.0)
    def score(self,h,r,t):
        return -torch.norm(self.ent(h)+self.rel(r)-self.ent(t),p=1,dim=1)
    def loss(self,h,r,t):
        nt=torch.randint(0,self.ent.num_embeddings,(h.size(0),),device=h.device)
        return self.crit(self.score(h,r,t),self.score(h,r,nt),torch.ones(h.size(0),device=h.device))

KGE={"distmult":DistMult,"transe":TransE}

def load_triplets(csv_path):
    """Read a PrimeKG-style csv with x_name/relation/y_name (or head/relation/tail)."""
    df=pd.read_csv(csv_path)
    if {"x_name","relation","y_name"}.issubset(df.columns):
        x,y,r=df["x_name"],df["y_name"],df["relation"]
    elif {"head","relation","tail"}.issubset(df.columns):
        x,y,r=df["head"],df["tail"],df["relation"]
    else:
        raise ValueError(f"{csv_path}: need x_name/relation/y_name or head/relation/tail; got {df.columns.tolist()}")
    ents=sorted(set(x)|set(y)); rels=sorted(set(r))
    e2i={n:i for i,n in enumerate(ents)}; r2i={n:i for i,n in enumerate(rels)}
    arr=np.stack([x.map(e2i).values, r.map(r2i).values, y.map(e2i).values]).T.astype(np.int64)
    return torch.from_numpy(arr), e2i, r2i

def train_kge(csv_path,out_dir,model="distmult",dim=128,epochs=50,bs=512,lr=0.005,seed=2026,device="cpu"):
    out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    trip,e2i,r2i=load_triplets(csv_path)
    torch.manual_seed(seed); np.random.seed(seed)
    dev=torch.device(device)
    m=KGE[model](len(e2i),len(r2i),dim).to(dev); opt=torch.optim.Adam(m.parameters(),lr=lr)
    n=len(trip); losses=[]
    for ep in range(epochs):
        perm=torch.randperm(n); tot=0; nb=0
        for i in range(0,n,bs):
            b=trip[perm[i:i+bs]].to(dev)
            opt.zero_grad(); loss=m.loss(b[:,0],b[:,1],b[:,2]); loss.backward(); opt.step()
            tot+=loss.item(); nb+=1
        losses.append(tot/max(nb,1))
        if (ep+1)%10==0 or ep==0: print(f"  {model} ep{ep+1}/{epochs} loss={losses[-1]:.4f}",flush=True)
    emb=m.ent.weight.detach().cpu().numpy()
    np.save(out/f"{model}_emb.npy",emb)
    (out/f"{model}_entity2id.json").write_text(json.dumps(e2i,ensure_ascii=False))
    (out/f"{model}_relation2id.json").write_text(json.dumps(r2i,ensure_ascii=False))
    (out/f"{model}_loss.json").write_text(json.dumps(losses))
    return {"emb":emb,"e2i":e2i,"r2i":r2i,"losses":losses,"model":model}

# ---------------- Graph encoders ----------------
class RGCNLayer(nn.Module):
    """Simplified relational GCN layer (the 'traditional' baseline)."""
    def __init__(self,in_dim,out_dim,n_rel):
        super().__init__()
        self.deg=nn.ModuleList([nn.Linear(in_dim,out_dim) for _ in range(n_rel)])
        self.self_loop=nn.Linear(in_dim,out_dim)
        self.act=nn.ReLU()
    def forward(self,x,edge_index,edge_type):
        out=self.self_loop(x)
        for r,lin in enumerate(self.deg):
            mask=(edge_type==r)
            if mask.any():
                src,dst=edge_index[0][mask],edge_index[1][mask]
                agg=torch.zeros_like(out)
                agg.index_add_(0,dst,lin(x[src]))
                out=out+agg
        return self.act(out)

class GraphTransformerLayer(nn.Module):
    """Graphormer-style transformer layer with relation-aware edge bias.

    attn_bias: [B,N,N,H] additive bias added to attention logits (per head),
    built from the induced subgraph's typed edges (GraphLLM structured reasoning).
    """
    def __init__(self,d_model,nhead,ff=None,n_rel=64,drop=0.1):
        super().__init__()
        ff=ff or 4*d_model
        self.h=nhead; self.d=d_model
        self.qkv=nn.Linear(d_model,3*d_model)
        self.proj=nn.Linear(d_model,d_model)
        self.norm1=nn.LayerNorm(d_model); self.norm2=nn.LayerNorm(d_model)
        self.ff=nn.Sequential(nn.Linear(d_model,ff),nn.GELU(),nn.Dropout(drop),nn.Linear(ff,d_model))
        self.drop=nn.Dropout(drop)
    def forward(self,x,pad_mask=None,attn_bias=None):
        # x:[B,N,D]; pad_mask:[B,N] True=pad; attn_bias:[B,H,N,N] or None
        B,N,D=x.shape; H=self.h
        qkv=self.qkv(x).reshape(B,N,3,H,D//H).permute(2,0,3,1,4)  # [3,B,H,N,Dh]
        q,k,v=qkv[0],qkv[1],qkv[2]
        scores=torch.matmul(q,k.transpose(-1,-2))/math.sqrt(D//H)   # [B,H,N,N]
        if attn_bias is not None:
            scores=scores+attn_bias
        if pad_mask is not None:
            # mask keys that are padding -> -inf
            scores=scores.masked_fill(pad_mask[:,None,None,:].bool(),float('-inf'))
        attn=torch.softmax(scores,dim=-1); attn=self.drop(attn)
        out=torch.matmul(attn,v).transpose(1,2).reshape(B,N,D)
        out=self.proj(out)
        x=self.norm1(x+out); x=self.norm2(x+self.ff(x)); return x

def subgraph_for_patient(seed_nodes, kg_edge_index, kg_edge_type, kg_x, max_nodes=24, hops=1):
    """Extract a local entity subgraph around a patient's seed entities.

    Returns node indices (into kg_x) forming the induced subgraph within `hops`.
    """
    adj={}
    src,dst=kg_edge_index[0],kg_edge_index[1]
    for s,d in zip(src.tolist(),dst.tolist()):
        adj.setdefault(s,set()).add(d); adj.setdefault(d,set()).add(s)
    seen=set(seed_nodes); frontier=set(seed_nodes)
    for _ in range(hops):
        nxt=set()
        for u in frontier:
            nxt|=adj.get(u,set())
        nxt-=seen; seen|=nxt; frontier=nxt
        if len(seen)>=max_nodes: break
    nodes=sorted(seen)[:max_nodes]
    return nodes
