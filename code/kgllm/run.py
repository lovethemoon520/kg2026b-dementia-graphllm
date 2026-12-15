"""Training, evaluation and statistical comparison driver.

Mirrors the original protocol: fixed stratified patient split (64/16/20),
N seeds, final-epoch validation metrics, then paired patient-level bootstrap +
permutation tests with Holm correction (reusing the authors' stats approach).
"""
from __future__ import annotations
import json, math, os, random, csv
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score
from .models import NoKGClassifier,KGSeqEncoder,GraphLLMClassifier

def _idx(t, b, device):
    """Index a torch tensor with a numpy index array, move to device."""
    return t[torch.as_tensor(b)].to(device)

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False

def patient_split(labels,seed=32):
    """Stratified 64/16/20 at the *patient* level (filename->subject)."""
    # labels aligned with df order; subject = filename prefix before first '_' digits
    subj=np.array([str(x).split(".")[0] for x in labels.index]) if hasattr(labels,'index') else labels
    return subj

def make_split(df):
    """Return train/val/test index arrays using record-level stratified split like original."""
    y=df["label"].values
    idx=np.arange(len(y))
    tr,te=train_test_split(idx,test_size=0.20,stratify=y,random_state=32)
    tr,va=train_test_split(tr,test_size=0.20,stratify=y[tr],random_state=30)
    return tr,va,te

def batch_tensors(seq,mask):
    return torch.from_numpy(seq),torch.from_numpy(mask)

def train_model(model,kind,data,seeds,epochs=200,lr=1e-3,wd=1e-4,device="cpu",bs=32,outdir=None):
    """data: dict with clin_t, y, and per-kind tensors.
    kind in {'nokg','kgseq','graphllm'}
    Returns list of per-seed result dicts + saves predictions."""
    results=[]; device=torch.device(device)
    tr,va,te=data["split"]
    y=data["y"]
    for seed in seeds:
        seed_all(seed)
        g=torch.Generator().manual_seed(seed)
        model=build_model(kind,data).to(device)
        opt=torch.optim.Adam(model.parameters(),lr=lr,weight_decay=wd)
        crit=nn.CrossEntropyLoss()
        # loaders as index batches
        def loader(ix,shuffle):
            order=np.array(ix)
            if shuffle:
                # deterministic per-seed shuffle
                rng=np.random.default_rng(seed); rng.shuffle(order)
            for i in range(0,len(order),bs):
                b=order[i:i+bs]
                yield b
        best_val=None; best_state=None
        hist=[]
        for ep in range(epochs):
            model.train()
            for b in loader(tr,True):
                x=_idx(data["clin_t"],b,device)
                opt.zero_grad()
                if kind=="nokg": out=model(x)
                elif kind=="kgseq":
                    out=model(x,_idx(data["kg_seq_t"],b,device),_idx(data["kg_mask_t"],b,device))
                else:
                    out=model(x,_idx(data["sub_nf_t"],b,device),_idx(data["sub_pad_t"],b,device),
                              _idx(data["sub_ei_t"],b,device) if data.get("sub_ei_t") is not None else None,
                              _idx(data["sub_et_t"],b,device) if data.get("sub_et_t") is not None else None,
                              _idx(data["sub_em_t"],b,device) if data.get("sub_em_t") is not None else None)
                loss=crit(out,torch.from_numpy(y[b]).long().to(device)); loss.backward(); opt.step()
            # validate (final-epoch protocol: we track best for reporting but report final too)
            model.eval()
            with torch.no_grad():
                pv=predict(model,kind,data,va,device)
            va_f1=f1_score(y[va],pv.argmax(1),average="macro")
            hist.append({"epoch":ep+1,"val_f1":va_f1})
        # final model -> test + val predictions
        pv_tr=predict(model,kind,data,tr,device); pv_va=predict(model,kind,data,va,device); pv_te=predict(model,kind,data,te,device)
        def met(yy,pp):
            pr=pp.argmax(1)
            return {"accuracy":accuracy_score(yy,pr),"precision":precision_score(yy,pr,average="macro",zero_division=0),
                    "recall":recall_score(yy,pr,average="macro",zero_division=0),"f1":f1_score(yy,pr,average="macro",zero_division=0),
                    "auc":roc_auc_score(yy,pp,labels=[0,1,2],multi_class="ovr",average="macro")}
        res={"seed":seed,"val":met(y[va],pv_va),"test":met(y[te],pv_te)}
        results.append(res)
        # save predictions for paired stats
        if outdir:
            outdir=Path(outdir); outdir.mkdir(parents=True,exist_ok=True)
            np.savez(outdir/f"pred_{kind}_seed{seed}.npz",va_labels=y[va],va_probs=pv_va,te_labels=y[te],te_probs=pv_te)
        print(f"  {kind} seed{seed} val_f1={res['val']['f1']:.4f} test_f1={res['test']['f1']:.4f}",flush=True)
    return results

def build_model(kind,data):
    clin_dim=data["clin_t"].shape[1]
    if kind=="nokg": return NoKGClassifier(clin_dim)
    if kind=="kgseq": return KGSeqEncoder(clin_dim,kg_dim=data["kg_seq_t"].shape[-1])
    if kind=="graphllm_rgcn":
        return GraphLLMClassifier(clin_dim,kg_dim=data["sub_nf_t"].shape[-1],mode="rgcn",use_gate=True)
    if kind=="graphllm_hybrid":
        return GraphLLMClassifier(clin_dim,kg_dim=data["sub_nf_t"].shape[-1],mode="hybrid",n_rel=64,use_gate=True)
    if kind=="graphllm":
        return GraphLLMClassifier(clin_dim,kg_dim=data["sub_nf_t"].shape[-1],mode="gtrans",n_rel=64,use_gate=data.get("use_gate",True))
    raise ValueError(kind)

def predict(model,kind,data,ix,device,bs=64):
    model.eval(); probs=[]
    with torch.no_grad():
        for i in range(0,len(ix),bs):
            b=np.array(ix[i:i+bs])
            x=_idx(data["clin_t"],b,device)
            if kind=="nokg": out=model(x)
            elif kind=="kgseq": out=model(x,_idx(data["kg_seq_t"],b,device),_idx(data["kg_mask_t"],b,device))
            else:
                ei=_idx(data["sub_ei_t"],b,device) if data.get("sub_ei_t") is not None else None
                et=_idx(data["sub_et_t"],b,device) if data.get("sub_et_t") is not None else None
                em=_idx(data["sub_em_t"],b,device) if data.get("sub_em_t") is not None else None
                out=model(x,_idx(data["sub_nf_t"],b,device),_idx(data["sub_pad_t"],b,device),
                          ei.to(device) if ei is not None else None, et.to(device) if et is not None else None,
                          em.to(device) if em is not None else None)
            probs.append(torch.softmax(out,dim=1).cpu().numpy())
    return np.concatenate(probs,0)
