"""Multimodal knowledge-guided classifiers.

Three KG-integration strategies compared:
  - NoKG      : clinical features only (ablation lower bound)
  - KGE-Seq   : baseline PrimeKGL-style — patient entity list -> KGE embedding lookup -> cross-attention
  - GraphLLM  : our method — patient entity list -> induced subgraph -> GraphTransformer/R-GCN encode -> pool -> fuse
  - GraphRAG  : variant with relation-aware retrieval + knowledge-quality gating
"""
from __future__ import annotations
import torch, torch.nn as nn, torch.nn.functional as F

class CrossAttn(nn.Module):
    def __init__(self,d,h=4,dr=0.2):
        super().__init__(); self.attn=nn.MultiheadAttention(d,h,batch_first=True,dropout=dr); self.norm=nn.LayerNorm(d)
    def forward(self,q,k,v,pad=None):
        o,_=self.attn(q,k,v,key_padding_mask=pad); return self.norm(q+o)

class KGSeqEncoder(nn.Module):
    """Baseline: project KGE entity embeddings, cross-attend clinical query."""
    def __init__(self,clin_dim,kg_dim=128,emb=128,h=4):
        super().__init__()
        self.clin=nn.Sequential(nn.Linear(clin_dim,64),nn.ReLU(),nn.Linear(64,emb),nn.LayerNorm(emb))
        self.kgproj=nn.Sequential(nn.Linear(kg_dim,64),nn.ReLU(),nn.Linear(64,emb))
        self.attn=CrossAttn(emb,h)
        self.head=nn.Sequential(nn.Linear(emb*2,64),nn.ReLU(),nn.Dropout(0.2),nn.Linear(64,3))
    def forward(self,x,kg_seq,kg_mask):
        # x:[B,C]; kg_seq:[B,S,D]; kg_mask:[B,S] True=pad
        c=self.clin(x).unsqueeze(1)                 # [B,1,E]
        k=self.kgproj(kg_seq)                        # [B,S,E]
        pad=kg_mask.bool()
        # avoid all-pad rows
        empty=pad.all(dim=1)
        if empty.any():
            pad=pad.clone(); pad[empty,0]=False; k=k.clone(); k[empty,0]=0
        enh=self.attn(c,k,k,pad).squeeze(1)          # [B,E]
        return self.head(torch.cat([c.squeeze(1),enh],dim=1))

class GraphEncoder(nn.Module):
    """Encodes a patient subgraph into a knowledge vector.

    mode='rgcn'  -> relational GCN layers (traditional baseline to be replaced)
    mode='gtrans'-> GraphTransformer layers (our GraphLLM core)
    """
    def __init__(self,node_dim=128,emb=128,mode="gtrans",n_rel=64,n_layers=2,h=4):
        super().__init__(); self.mode=mode; self.emb=emb
        self.inp=nn.Linear(node_dim,emb)
        self.n_rel=n_rel
        if mode=="rgcn":
            from .kge import RGCNLayer
            self.layers=nn.ModuleList([RGCNLayer(emb,emb,n_rel) for _ in range(n_layers)])
            self.rel_bias=None
        elif mode=="hybrid":
            from .kge import RGCNLayer, GraphTransformerLayer
            self.mp_layers=nn.ModuleList([RGCNLayer(emb,emb,n_rel) for _ in range(n_layers)])
            self.tr_layers=nn.ModuleList([GraphTransformerLayer(emb,h,n_rel=n_rel) for _ in range(n_layers)])
            self.rel_bias=nn.Embedding(n_rel,h)
            self.layers=self.tr_layers
        else:
            from .kge import GraphTransformerLayer
            self.layers=nn.ModuleList([GraphTransformerLayer(emb,h,n_rel=n_rel) for _ in range(n_layers)])
            # relation -> per-head additive attention bias (shared across layers)
            self.rel_bias=nn.Embedding(n_rel,h)
        self.pool=nn.Linear(emb,emb)
    def _edge_bias(self,edge_index,edge_type,edge_mask,N):
        # edge_index:[B,2,Emax]; edge_type:[B,Emax]; edge_mask:[B,Emax] True=valid
        # returns [B,H,N,N] additive bias; undirected (symmetric) relation bias.
        B=edge_index.shape[0]; H=self.layers[0].h
        bias=torch.zeros(B,H,N,N,device=edge_index.device,dtype=self.rel_bias.weight.dtype)
        for b in range(B):
            valid=edge_mask[b].bool()
            ei=edge_index[b][:,valid]; et=edge_type[b][valid]
            if ei.shape[1]==0: continue
            rbv=self.rel_bias(et.clamp(max=self.rel_bias.num_embeddings-1))  # [E,H]
            src,dst=ei[0],ei[1]
            for h in range(H):
                bias[b,h,dst,src]=bias[b,h,dst,src]+rbv[:,h]
                bias[b,h,src,dst]=bias[b,h,src,dst]+rbv[:,h]
        return bias

    def forward(self,node_feat,pad_mask,edge_index=None,edge_type=None,edge_mask=None):
        # node_feat:[B,N,D]; pad_mask:[B,N] True=pad
        # edge_index:[B,2,Emax] padded; edge_type:[B,Emax]; edge_mask:[B,Emax] True=valid
        x=self.inp(node_feat)                        # [B,N,E]
        B,N,E=x.shape
        if self.mode=="rgcn" and edge_index is not None:
            xs=[]
            for b in range(B):
                if edge_mask is not None:
                    valid=edge_mask[b].bool()
                    ei=edge_index[b][:,valid]; et=edge_type[b][valid]
                else:
                    ei=edge_index[b]; et=edge_type[b]
                xb=x[b]
                for layer in self.layers:
                    xb=layer(xb,ei,et)
                xs.append(xb)
            x=torch.stack(xs,0)
        elif self.mode=="hybrid" and edge_index is not None:
            # Stage 1: relational message passing per sample
            xs=[]
            for b in range(B):
                if edge_mask is not None:
                    valid=edge_mask[b].bool()
                    ei=edge_index[b][:,valid]; et=edge_type[b][valid]
                else:
                    ei=edge_index[b]; et=edge_type[b]
                xb=x[b]
                for layer in self.mp_layers:
                    xb=layer(xb,ei,et)
                xs.append(xb)
            x=torch.stack(xs,0)
            # Stage 2: transformer readout with relation edge-bias
            attn_bias=self._edge_bias(edge_index,edge_type,edge_mask,x.shape[1]) if edge_mask is not None else None
            pm=pad_mask
            for layer in self.tr_layers:
                x=layer(x,pad_mask=pm,attn_bias=attn_bias)
        else:
            attn_bias=None
            if edge_index is not None and edge_mask is not None:
                attn_bias=self._edge_bias(edge_index,edge_type,edge_mask,x.shape[1])
            pm = pad_mask
            for layer in self.layers:
                x=layer(x,pad_mask=pm,attn_bias=attn_bias)
        m=(~pad_mask).unsqueeze(-1).float()
        pooled=(x*m).sum(1)/m.sum(1).clamp(min=1)
        return self.pool(pooled)                     # [B,E]

class GraphLLMClassifier(nn.Module):
    """Our method: clinical encoder + graph-encoded knowledge + gated fusion."""
    def __init__(self,clin_dim,kg_dim=128,emb=128,mode="gtrans",n_rel=64,use_gate=True):
        super().__init__()
        self.clin=nn.Sequential(nn.Linear(clin_dim,64),nn.ReLU(),nn.Dropout(0.2),nn.Linear(64,emb),nn.LayerNorm(emb))
        self.genc=GraphEncoder(kg_dim,emb,mode=mode,n_rel=n_rel)
        self.gate=nn.Sequential(nn.Linear(emb*2,emb),nn.Sigmoid()) if use_gate else None
        self.head=nn.Sequential(nn.Linear(emb*2,64),nn.ReLU(),nn.Dropout(0.2),nn.Linear(64,3))
    def forward(self,x,node_feat,pad_mask,edge_index=None,edge_type=None,edge_mask=None):
        c=self.clin(x); g=self.genc(node_feat,pad_mask,edge_index,edge_type,edge_mask)
        if self.gate is not None:
            w=self.gate(torch.cat([c,g],1)); g=g*w
        return self.head(torch.cat([c,g],1))

class NoKGClassifier(nn.Module):
    def __init__(self,clin_dim,emb=128):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(clin_dim,64),nn.ReLU(),nn.Dropout(0.2),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,3))
    def forward(self,x,*a,**k): return self.net(x)
