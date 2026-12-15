import sys, numpy as np, torch, json
sys.path.insert(0,"code")
from kgllm.run import train_model
from pathlib import Path
z=np.load("results/tensors_dh_full.npz")
data={k:z[k] for k in z.files}; data["split"]=(data["tr"],data["va"],data["te"])
for k in ["clin","kg_seq","kg_mask","sub_nf","sub_pad","sub_ei","sub_et","sub_em"]:
    data[k+"_t"]=torch.from_numpy(data[k])
outdir=Path("results/exp_full"); outdir.mkdir(exist_ok=True)
allres={}
for m in ["nokg","kgseq","graphllm_hybrid"]:
    res=train_model(None,m,data,seeds=[0,1,2],epochs=50,lr=1e-3,device="cpu",outdir=outdir)
    agg={k:float(np.mean([r["test"][k] for r in res])) for k in res[0]["test"]}
    allres[m]={"per_seed":[r["test"] for r in res],"mean":agg}
    print(m,"MEAN",{k:round(v,4) for k,v in agg.items()},flush=True)
(outdir/"results.json").write_text(json.dumps(allres,indent=2))
