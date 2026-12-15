#!/usr/bin/env bash
# Reproduce GraphRAG-KGL experiments (CPU-friendly).
set -e
python -m venv env && source env/bin/activate
pip install -r requirements.txt
# 1. Build cohort + entity mapping
python code/kgllm/cohort.py data/seeds/AIBL_Seed_DementiaHKG.csv
# 2. Train KGE on DementiaHKG_all
python - <<'PY'
import sys; sys.path.insert(0,"code")
from kgllm.kge import train_kge
train_kge("data/demrkg/DementiaHKG_all.csv","results/kge_dementia","distmult",dim=128,epochs=80,bs=512,lr=0.005)
PY
# 3. Build tensors (low-info + full)
python - <<'PY'
import sys; sys.path.insert(0,"code")
from kgllm.prep import prep
from kgllm.dataset import CLIN_LOW,CLIN_COLS
prep("data/cohort/AIBL诊断.csv","data/cohort/AIBL-PrimeKG-Raw-Entities.json","results/kge_dementia","data/demrkg/DementiaHKG_all.csv","results/tensors_dh_low.npz",max_seq=16,max_nodes=32,hops=2,clin_cols=CLIN_LOW)
prep("data/cohort/AIBL诊断.csv","data/cohort/AIBL-PrimeKG-Raw-Entities.json","results/kge_dementia","data/demrkg/DementiaHKG_all.csv","results/tensors_dh_full.npz",max_seq=16,max_nodes=32,hops=2,clin_cols=CLIN_COLS)
PY
# 4. Run experiments
python code/kgllm/experiment.py results/tensors_dh_low.npz results/exp_low 80 0,1,2,3,4
python code/kgllm/analyze.py results/exp_low
