import sys, numpy as np, torch, json
sys.path.insert(0,"code")
from kgllm.run import train_model
from kgllm.dataset import CLIN_LOW,CLIN_COLS
from pathlib import Path

def load(f):
    z=np.load(f); d={k:z[k] for k in z.files}; d["split"]=(d["tr"],d["va"],d["te"])
    for k in ["clin","kg_seq","kg_mask","sub_nf","sub_pad","sub_ei","sub_et","sub_em"]:
        d[k+"_t"]=torch.from_numpy(d[k])
    return d

def run(tensor,methods,seeds,epochs,outdir,lr=1e-3):
    data=load(tensor); outdir=Path(outdir); outdir.mkdir(parents=True,exist_ok=True)
    allres={}
    for m in methods:
        res=train_model(None,m,data,seeds=seeds,epochs=epochs,lr=lr,device="cpu",outdir=outdir)
        # aggregate test metrics
        agg={k:float(np.mean([r["test"][k] for r in res])) for k in res[0]["test"]}
        allres[m]={"per_seed":[r["test"] for r in res],"mean":agg}
        print(m,"MEAN TEST",{k:round(v,4) for k,v in agg.items()},flush=True)
    (outdir/"results.json").write_text(json.dumps(allres,indent=2))
    return allres

if __name__=="__main__":
    tensor=sys.argv[1]; outdir=sys.argv[2]
    epochs=int(sys.argv[3]) if len(sys.argv)>3 else 80
    seeds=[int(x) for x in (sys.argv[4].split(",") if len(sys.argv)>4 else ["0","1","2","3","4"])]
    methods=["nokg","kgseq","graphllm_hybrid","graphllm_rgcn","graphllm"]
    run(tensor,methods,seeds,epochs,outdir)
