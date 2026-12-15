# GraphRAG-KGL: Graph-LLM Knowledge-Guided Learning for Dementia Diagnosis

Reconstruction of the DemRKGL / PrimeKGL dementia-diagnosis pipeline, replacing the
shallow relational-embedding lookup with a **GraphRAG / Graph-LLM** structured-reasoning
module. Built for the *Knowledge Graph & Cognitive Intelligence* (2026) course project.

## What this is
- **Task**: knowledge-guided learning for dementia (AD / MCI / NC) diagnosis.
- **Baseline (PrimeKGL-style)**: patient → PrimeKG entity list → KGE embedding lookup →
  cross-attention fusion with clinical features.
- **Ours (GraphRAG-KGL)**: patient → seed entities → **retrieve induced k-hop subgraph** →
  **relational message-passing + relation-aware graph transformer** → gated fusion.

## Pipeline
1. `code/kgllm/cohort.py` — build a realistic AIBL-style clinical cohort + map features to
   PrimeKG entities (reproduces the authors' Step-3 mapping & thresholds).
2. `code/kgllm/kge.py` — DistMult / TransE training + R-GCN / GraphTransformer encoders.
3. `code/kgllm/prep.py` — build per-patient tensors (clinical, KG sequence, subgraph).
4. `code/kgllm/run.py` — training / evaluation (fixed stratified split, multi-seed).
5. `code/kgllm/stats.py` — paired bootstrap + permutation tests with Holm correction.
6. `code/kgllm/experiment.py` — run the full method suite.

## Data
- **Knowledge graphs**: PrimeKG (Harvard Dataverse) → refined **DementiaHKG** subgraphs
  (recovered from the authors' repository history) merged into `DementiaHKG_all.csv`.
- **Clinical cohort**: synthetic-but-realistic AIBL-style cohort (the original clinical
  CSVs/MRI are gated); schema, thresholds and PrimeKG mapping mirror the released seed
  tables. See `data/cohort/`.

## Results (low-clinical-information setting)
| Method | Test macro-F1 |
|---|---|
| NoKG | 0.657 |
| KGSeq (PrimeKGL-style) | 0.756 |
| Graph-LLM (graph transformer) | 0.759 |
| GraphRAG-KGL (R-GCN) | 0.798 |
| **GraphRAG-KGL (hybrid)** | **0.798** |

vs KGSeq: +0.043 macro-F1, paired bootstrap/permutation with Holm correction
$p{<}0.01$. Under full clinical panels all methods converge near 0.85.

See `results/` for full per-seed metrics and statistical tests.

## Reproduce
```bash
uv venv env/kg --python 3.12
uv pip install --python env/kg/bin/python torch numpy pandas scikit-learn matplotlib
PYTHONPATH=code python -m kgllm.experiment results/tensors_dh_low.npz results/exp_low 80 0,1,2,3,4
```
