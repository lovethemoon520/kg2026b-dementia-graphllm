"""Turn a clinical cohort + KG into tensors for the classifiers.

For each patient we produce:
  clin   : clinical feature vector (EHR+BIO combined, standardized)
  nodes  : list of PrimeKG entity names (seed entities)
  kg_seq : [S,D] KGE embedding lookup (baseline)
  kg_mask: [S] True=pad
  subgraph: induced entity subgraph -> node features [N,D], edge_index [2,E], edge_type [E], pad_mask [N]
"""
from __future__ import annotations
import json
import numpy as np, pandas as pd, torch
from pathlib import Path
from .kge import subgraph_for_patient

CLIN_COLS=["mmse","cdr","lm_imm","lm_del","age","apoe","gender"]  # AIBL-style
CLIN_LOW=["age","gender","mmse"]  # low-info setting: demographics + one noisy cognitive score

def load_cohort(csv_path):
    df=pd.read_csv(csv_path)
    return df

def clin_matrix(df, cols=None):
    if cols is None: cols=CLIN_COLS
    X=df[reindex(df,cols)].values.astype(np.float32)
    X=np.nan_to_num(X,nan=0.0)
    mu=X.mean(0); sd=X.std(0)+1e-6
    return (X-mu)/sd, mu, sd

def reindex(df,cols):
    for c in cols:
        if c not in df.columns: df[c]=0.0
    return cols

def entity_seq(entity_dict, entity2id, emb, max_len):
    """Return [max_len,D] embeddings and [max_len] mask(True=pad)."""
    pad="[PAD]"; D=emb.shape[1]
    nodes=entity_dict.get("input_nodes",[])[:max_len]
    vecs=[]; mask=[]
    for i in range(max_len):
        n=nodes[i] if i<len(nodes) else pad
        if n!=pad and n in entity2id:
            vecs.append(emb[entity2id[n]]); mask.append(False)
        else:
            vecs.append(np.zeros(D,np.float32)); mask.append(True)
    return np.stack(vecs), np.array(mask,dtype=bool)

def build_graph_index(csv_path):
    """Return edge_index[2,E], edge_type[E], node->idx, and node feature source names."""
    df=pd.read_csv(csv_path)
    if {"x_name","relation","y_name"}.issubset(df.columns):
        x,y,r=df["x_name"].values,df["y_name"].values,df["relation"].values
    else:
        x,y,r=df["head"].values,df["tail"].values,df["relation"].values
    nodes=sorted(set(x)|set(y)); n2i={n:i for i,n in enumerate(nodes)}
    rels=sorted(set(r)); r2i={n:i for i,n in enumerate(rels)}
    ei=np.stack([np.array([n2i[a] for a in x]),np.array([n2i[b] for b in y])])
    et=np.array([r2i[v] for v in r],dtype=np.int64)
    return ei,et,n2i,r2i,nodes

def patient_subgraph(seed_names, n2i, ei, et, node_kge_lookup, max_nodes=24, hops=1):
    """Induced subgraph around seed entities; node feats from KGE emb (or zeros)."""
    seeds=[n2i[s] for s in seed_names if s in n2i]
    if not seeds: return None
    # local adjacency
    adj={}
    for s,d,t in zip(ei[0].tolist(),ei[1].tolist(),et.tolist()):
        adj.setdefault(s,[]).append((d,t)); adj.setdefault(d,[]).append((s,t))
    # BFS-order node selection so the induced subgraph stays connected.
    order=[]; seen_set=set()
    frontier=list(seeds)
    for u in frontier:
        if u not in seen_set: seen_set.add(u); order.append(u)
    for _ in range(hops):
        nxt=[]
        for u in frontier:
            for v,_ in adj.get(u,[]):
                if v not in seen_set:
                    seen_set.add(v); nxt.append(v); order.append(v)
        frontier=nxt
        if len(order)>=max_nodes: break
    nodes=order[:max_nodes]
    idx={n:i for i,n in enumerate(nodes)}
    # node features: use KGE embedding if available else zeros
    D=node_kge_lookup.shape[1] if node_kge_lookup is not None else 128
    nf=np.zeros((len(nodes),D),np.float32)
    for n,i in idx.items():
        if node_kge_lookup is not None and n<len(node_kge_lookup):
            nf[i]=node_kge_lookup[n]
    # edges within induced subgraph
    es=[];et_=[]
    for s,nb in adj.items():
        if s in idx:
            for d,t in nb:
                if d in idx and idx[s]<idx[d]:
                    es.append((idx[s],idx[d])); et_.append(t)
    if es:
        ee=np.array(es).T; ett=np.array(et_,dtype=np.int64)
    else:
        ee=np.zeros((2,0),dtype=np.int64); ett=np.zeros(0,dtype=np.int64)
    pad=np.zeros(len(nodes),dtype=bool)
    return nf,ee,ett,pad,nodes
