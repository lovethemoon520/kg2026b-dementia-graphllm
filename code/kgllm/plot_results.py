import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

def load_results(d):
    return json.load(open(Path(d)/"results.json"))

def bar_chart(res,out):
    methods=list(res.keys())
    f1=[res[m]["mean"]["f1"] for m in methods]
    auc=[res[m]["mean"]["auc"] for m in methods]
    labels=["NoKG","KGSeq\n(PrimeKGL)","GraphLLM\n(GT)","R-GCN","GraphRAG-KGL\n(hybrid)"]
    x=np.arange(len(methods)); w=0.38
    fig,ax=plt.subplots(figsize=(7,3.6))
    ax.bar(x-w/2,f1,w,label="macro-F1",color="#4C78A8")
    ax.bar(x+w/2,auc,w,label="macro-AUC",color="#F58518")
    ax.set_xticks(x); ax.set_xticklabels(labels,fontsize=8)
    ax.set_ylabel("Score"); ax.set_ylim(0,1); ax.legend(fontsize=8); ax.grid(axis="y",alpha=.3)
    ax.set_title("Test performance (low-clinical-information setting)")
    plt.tight_layout(); plt.savefig(out,dpi=200); plt.close()

def efficiency_chart(eff,out):
    names=["NoKG","KGSeq","GraphLLM-GT","R-GCN","GraphRAG-KGL"]
    keys=["NoKG","KGSeq (PrimeKGL)","GraphLLM-GT","R-GCN (ablation)","GraphRAG-KGL (ours)"]
    params=[eff[k]["params"]/1e3 for k in keys]  # K params
    lat=[eff[k]["latency_ms"] for k in keys]
    # bubble size ~ params
    fig,ax=plt.subplots(figsize=(6,4))
    for n,p,l in zip(names,params,lat):
        ax.scatter(l,p,s=80+p*2,color="#4C78A8",alpha=.8)
        ax.annotate(n,(l,p),fontsize=7,xytext=(4,4),textcoords="offset points")
    ax.set_xlabel("Inference latency (ms/sample, log)"); ax.set_ylabel("Parameters (K)")
    ax.set_xscale("log"); ax.grid(alpha=.3)
    ax.set_title("Efficiency: params vs latency (bubble ∝ params)")
    plt.tight_layout(); plt.savefig(out,dpi=200); plt.close()

if __name__=="__main__":
    res=load_results("results/exp_low")
    bar_chart(res,"figures/performance_low.pdf")
    eff=json.load(open("results/efficiency.json"))
    efficiency_chart(eff,"figures/efficiency.pdf")
    print("figures written")
