"""Compute model size, FLOPs estimate, and measured efficiency for the bubble chart."""
from __future__ import annotations
import torch, numpy as np, time
from .models import NoKGClassifier,KGSeqEncoder,GraphLLMClassifier

def count_params(model):
    return sum(p.numel() for p in model.parameters())

def flops_estimate(model,kind,clin_dim,kg_seq_shape=None,sub_shape=None):
    """Rough FLOPs = 2*params per forward for dense layers + attention terms."""
    P=count_params(model)
    # empirical: report params*2 as proxy plus attention seq terms
    base=2*P
    extra=0
    if kind in ("graphllm","graphllm_hybrid","graphllm_rgcn") and sub_shape is not None:
        B,N,D=sub_shape  # node_feat [B,N,D]
        # transformer: ~ B*N*N*D per layer * layers(4) * 2
        extra+=B*N*N*D*8
    return base+extra

def measure(model,kind,data,n=32,device="cpu",iters=5):
    """Measure inference latency (ms/sample) and peak memory."""
    model.eval().to(device)
    clin=data["clin_t"][:n].to(device)
    with torch.no_grad():
        # warmup
        for _ in range(2):
            if kind=="nokg": model(clin)
            elif kind=="kgseq": model(clin,data["kg_seq_t"][:n].to(device),data["kg_mask_t"][:n].to(device))
            else:
                model(clin,data["sub_nf_t"][:n].to(device),data["sub_pad_t"][:n].to(device),
                      data["sub_ei_t"][:n].to(device),data["sub_et_t"][:n].to(device),data["sub_em_t"][:n].to(device))
        t=time.time()
        for _ in range(iters):
            if kind=="nokg": model(clin)
            elif kind=="kgseq": model(clin,data["kg_seq_t"][:n].to(device),data["kg_mask_t"][:n].to(device))
            else:
                model(clin,data["sub_nf_t"][:n].to(device),data["sub_pad_t"][:n].to(device),
                      data["sub_ei_t"][:n].to(device),data["sub_et_t"][:n].to(device),data["sub_em_t"][:n].to(device))
        dt=(time.time()-t)/iters
    return {"latency_ms":dt/n*1000,"batch":n,"iters":iters}
