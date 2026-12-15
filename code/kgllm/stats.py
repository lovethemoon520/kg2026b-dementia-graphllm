"""Statistical comparison: paired bootstrap + permutation tests with Holm correction.

Adapted from the authors' experiments/statistical_analysis.py protocol but self-contained.
Operates on per-seed prediction files produced by run.train_model(outdir=...).
"""
from __future__ import annotations
import numpy as np
from pathlib import Path
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score

def load_preds(pred_dir, kind, split="test"):
    """Load per-seed prob predictions; return list of (labels, probs) aligned across seeds."""
    files=sorted(Path(pred_dir).glob(f"pred_{kind}_seed*.npz"))
    out=[]
    for f in files:
        z=np.load(f)
        out.append((z[f"{split}_labels"], z[f"{split}_probs"]))
    return out

def metric(probs, labels, name="f1"):
    if name=="f1": return f1_score(labels,probs.argmax(1),average="macro")
    if name=="auc": return roc_auc_score(labels,probs,labels=[0,1,2],multi_class="ovr",average="macro")
    if name=="acc": return accuracy_score(labels,probs.argmax(1))
    raise ValueError(name)

def paired_bootstrap(preds_a, preds_b, metric_name="f1", n_boot=10000, seed=2026):
    """preds_a/preds_b: lists of (labels,probs) per seed. Align by seed order.
    Returns (mean_diff, ci_low, ci_high, p_two_sided)."""
    rng=np.random.default_rng(seed)
    diffs=[]
    K=len(preds_a)
    # per-seed metric diffs
    d_seed=np.array([metric(pb[1],pb[0],metric_name)-metric(pa[1],pa[0],metric_name)
                     for pa,pb in zip(preds_a,preds_b)])
    # bootstrap over patients within each seed, average diff across seeds
    boot=[]
    for _ in range(n_boot):
        ds=[]
        for pa,pb in zip(preds_a,preds_b):
            la,pa_=pa; lb,pb_=pb
            n=len(la); idx=rng.integers(0,n,n)
            try:
                ds.append(metric(pb_[idx],lb[idx],metric_name)-metric(pa_[idx],la[idx],metric_name))
            except Exception:
                ds.append(np.nan)
        boot.append(np.nanmean(ds))
    boot=np.array(boot)
    mean=float(np.mean(d_seed)); lo,hi=np.percentile(boot,[2.5,97.5])
    # two-sided p from bootstrap distribution centered at observed
    p=2*min(np.mean(boot<=0),np.mean(boot>=0))
    return mean,lo,hi,min(p,1.0),d_seed

def permutation_test(preds_a, preds_b, metric_name="f1", n_perm=5000, seed=2026):
    """Patient-level permutation: within each seed, randomly swap A/B predictions."""
    rng=np.random.default_rng(seed)
    obs=np.mean([metric(pb[1],pb[0],metric_name)-metric(pa[1],pa[0],metric_name)
                 for pa,pb in zip(preds_a,preds_b)])
    K=len(preds_a); cnt=0
    for _ in range(n_perm):
        ds=[]
        for pa,pb in zip(preds_a,preds_b):
            la,probs_a=pa; lb,probs_b=pb
            n=len(la)
            swap=rng.random(n)<0.5
            # swap probability vectors
            pa_use=np.where(swap[:,None],probs_b,probs_a)
            pb_use=np.where(swap[:,None],probs_a,probs_b)
            try:
                ds.append(metric(pb_use,lb,metric_name)-metric(pa_use,la,metric_name))
            except Exception: ds.append(np.nan)
        if abs(np.nanmean(ds))>=abs(obs): cnt+=1
    return obs,cnt/n_perm

def holm_adjust(pvals):
    """Holm-Bonferroni step-down adjustment."""
    m=len(pvals); order=np.argsort(pvals); adj=[0]*m; prev=0
    for rank,idx in enumerate(order):
        val=(m-rank)*pvals[idx]; val=max(val,prev); prev=min(val,1.0); adj[idx]=prev
    return adj

def compare_suite(pred_dir, methods, baseline, metric_name="f1", split="test"):
    """Compare each method vs baseline; return table."""
    base=load_preds(pred_dir,baseline,split)
    rows=[]
    for m in methods:
        if m==baseline: continue
        preds=load_preds(pred_dir,m,split)
        K=min(len(base),len(preds))
        mean,lo,hi,p,d=paired_bootstrap(base[:K],preds[:K],metric_name)
        obs,pp=permutation_test(base[:K],preds[:K],metric_name)
        rows.append({"method":m,"metric":metric_name,"mean_diff":mean,"ci":[lo,hi],
                     "boot_p":p,"perm_p":pp,"n_seeds":K})
    # Holm on perm_p
    ps=[r["perm_p"] for r in rows]; adj=holm_adjust(ps)
    for r,a in zip(rows,adj): r["holm_p"]=a
    return rows
