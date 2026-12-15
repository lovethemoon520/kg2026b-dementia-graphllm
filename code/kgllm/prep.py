"""Prepare tensors for one cohort+graph combo and cache to .npz/.pt."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from .dataset import load_cohort,clin_matrix,entity_seq,build_graph_index,patient_subgraph
from .run import make_split

def prep(cohort_csv,entities_json,kge_dir,graph_csv,out_npz,max_seq=16,max_nodes=24,hops=1,seed=32,clin_cols=None):
    df=load_cohort(cohort_csv)
    ent=json.load(open(entities_json))
    e2i=json.load(open(Path(kge_dir)/"distmult_entity2id.json"))
    emb=np.load(Path(kge_dir)/"distmult_emb.npy")
    # graph structure
    ei,et,n2i,r2i,nodes=build_graph_index(graph_csv)
    # map entity NAME -> position in KGE emb via e2i (entity names shared)
    # For node features we need embedding per graph-node index. Build name->kge vector.
    name2kge={name:emb[i] for name,i in e2i.items()}
    # node_kge_lookup indexed by graph node idx -> vector
    D=emb.shape[1]
    kg_node_feat=np.zeros((len(nodes),D),np.float32)
    for i,nm in enumerate(nodes):
        if nm in name2kge: kg_node_feat[i]=name2kge[nm]
    clin,mu,sd=clin_matrix(df,cols=clin_cols)
    y=df["label"].values.astype(np.int64)
    # per-patient tensors
    kg_seq=np.zeros((len(df),max_seq,D),np.float32); kg_mask=np.ones((len(df),max_seq),bool)
    # subgraph tensors (pad to max_nodes)
    N=len(df); NF=max_nodes
    sub_nf=np.zeros((N,NF,D),np.float32); sub_pad=np.ones((N,NF),bool)
    # edges vary; store as padded edge list max E
    # collect edges first
    edge_lists=[]; type_lists=[]
    for i,(_,row) in enumerate(df.iterrows()):
        pid=str(row["filename"]).strip()
        ed=ent.get(pid,{"input_nodes":[]})
        seq,mask=entity_seq(ed,e2i,emb,max_seq); kg_seq[i]=seq; kg_mask[i]=mask
        seeds=[n for n in ed.get("input_nodes",[]) if n!="[PAD]"]
        sg=patient_subgraph(seeds,n2i,ei,et,kg_node_feat,max_nodes=max_nodes,hops=hops)
        if sg is None:
            sub_pad[i,:]=True; edge_lists.append(np.zeros((2,0),np.int64)); type_lists.append(np.zeros(0,np.int64)); continue
        nf,ee,ett,pad,nd=sg
        sub_nf[i,:len(nf)]=nf; sub_pad[i,:len(nf)]=pad; sub_pad[i,len(nf):]=True
        edge_lists.append(ee); type_lists.append(ett)
    maxE=max((e.shape[1] for e in edge_lists),default=0)
    sub_ei=np.zeros((N,2,maxE),np.int64); sub_et=np.zeros((N,maxE),np.int64); sub_em=np.zeros((N,maxE),bool)
    for i,(ee,ett) in enumerate(zip(edge_lists,type_lists)):
        if ee.shape[1]>0:
            sub_ei[i,:,:ee.shape[1]]=ee; sub_et[i,:len(ett)]=ett; sub_em[i,:len(ett)]=True
    tr,va,te=make_split(df)
    np.savez_compressed(out_npz,clin=clin,y=y,kg_seq=kg_seq,kg_mask=kg_mask,
        sub_nf=sub_nf,sub_pad=sub_pad,sub_ei=sub_ei,sub_et=sub_et,sub_em=sub_em,
        tr=tr,va=va,te=te,mu=mu,sd=sd)
    print("saved",out_npz,"N",N,"maxE",maxE,"clin_dim",clin.shape[1])
    return dict(clin=clin,y=y,kg_seq=kg_seq,kg_mask=kg_mask,sub_nf=sub_nf,sub_pad=sub_pad,
                sub_ei=sub_ei,sub_et=sub_et,sub_em=sub_em,tr=tr,va=va,te=te)
