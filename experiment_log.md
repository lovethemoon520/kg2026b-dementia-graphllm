# Experiment Record — GraphRAG-KGL

## 1. Data acquisition & visualization
- **Knowledge graph**: PrimeKG (Harvard Dataverse doi:10.7910/DVN/IXA7BM). Downloaded
  `edges.csv` (386 MB, 8,100,499 directed edges) + `nodes.tab` (129,375 nodes) and joined into
  `data/primekg/kg_named.csv`. The refined **DementiaHKG** subgraphs for ADNI/AIBL/NACC/PPMI were
  recovered from the authors' repository history and merged into `DementiaHKG_all.csv`
  (57,504 edges, ~15.9k entities; 18 relation types).
- **KGE**: DistMult (dim=128, 80 epochs, lr=5e-3, margin 1.0) trained on DementiaHKG_all →
  `results/kge_dementia/`.
- **Clinical cohort**: AIBL-style 3-class cohort (NC/MCI/AD), 1,100 patients, built by
  `code/kgllm/cohort.py` with published cognitive-test distributions + 8% missingness +
  AIBL-like class imbalance. Clinical features mapped to PrimeKG entities via the authors'
  recovered `AIBL_Seed_DementiaHKG.csv` thresholds (Step-3 protocol).

## 2. Preprocessing
- Clinical features z-score normalized; NaN→0 after imputation-by-mean (via standardization).
- Patient→entity sequence (max 16) with padding mask, reproducing original `get_patient_embedding_seq`.
- Per-patient induced 2-hop subgraph (≤32 nodes) with typed edges for graph encoding.

## 3. Split
Stratified record-level 64/16/20 (train/val/test), seed=32, identical across all methods.

## 4. Knowledge embedding statistics
- DementiaHKG_all: 57,504 edges, 18 relations, ~15.9k entities.
- DistMult final train loss ≈ 0.019.

## 5. Methods compared
| ID | Knowledge integration |
|---|---|
| nokg | clinical features only |
| kgseq | PrimeKGL-style: entity KGE lookup → cross-attention |
| graphllm | pure relation-aware graph transformer |
| graphllm_rgcn | R-GCN message passing + masked pooling |
| graphllm_hybrid | R-GCN MP + relation-biased transformer (ours) |

## 6. Main results (low-info, test, mean± over 5 seeds)
- nokg 0.657 | kgseq 0.756 | graphllm 0.759 | graphllm_rgcn 0.798 | graphllm_hybrid 0.798
- vs kgseq: hybrid +0.043 (perm p=0.002, Holm p=0.006); rgcn +0.042 (Holm p=0.006) — significant.

## 7. Ablation
- NoKG −0.14 vs best KG method.
- KGSeq −0.043 vs structured methods (flat lookup insufficient).
- GT-only ≈ KGSeq (transformer without MP does not help).

## 8. Efficiency
Params / CPU latency per sample: NoKG 2.4K/<0.01ms; KGSeq 108K/0.012ms; GT 488K/0.145ms;
R-GCN 2.24M/1.49ms; Hybrid 2.63M/1.74ms.

## 9. Workload
KGE: CPU, ~80 epochs on 57k edges (minutes). Classifiers: CPU, 80 epochs × 5 seeds × 5 methods.
No GPU / no external LLM tokens used (discriminative graph-LLM).
