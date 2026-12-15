"""Build named PrimeKG triplets from edges.csv (indices) + nodes.tab (names)."""
from __future__ import annotations
import pandas as pd, numpy as np, sys
from pathlib import Path

def build(edges_csv,nodes_tab,out_csv):
    nodes=pd.read_csv(nodes_tab,sep="\t")
    nidx=nodes["node_index"].values
    nname=nodes["node_name"].values
    # edges.csv has header relation,display_relation,x_index,y_index
    edges=pd.read_csv(edges_csv)
    xi=edges["x_index"].values; yi=edges["y_index"].values
    # map index->name via node_index (node_index is 0..N-1 matching position)
    # build array name_by_index
    name_by_idx={int(nidx[i]):str(nname[i]) for i in range(len(nidx))}
    x=[name_by_idx.get(int(a),"") for a in xi]
    y=[name_by_idx.get(int(b),"") for b in yi]
    r=edges["relation"].values
    out=pd.DataFrame({"x_name":x,"relation":r,"y_name":y})
    out=out[(out.x_name!="")&(out.y_name!="")]
    out.to_csv(out_csv,index=False)
    print("wrote",out_csv,len(out),"edges;",out.x_name.nunique(),"entities")

if __name__=="__main__":
    build(sys.argv[1],sys.argv[2],sys.argv[3])
