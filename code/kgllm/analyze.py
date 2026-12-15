import sys, json
sys.path.insert(0,"code")
from kgllm.stats import compare_suite, load_preds
from pathlib import Path
import numpy as np

pred_dir=sys.argv[1] if len(sys.argv)>1 else "results/exp_low"
methods=["nokg","kgseq","graphllm_hybrid","graphllm_rgcn","graphllm"]
# compare each KG method vs nokg and vs kgseq(baseline)
for baseline in ["nokg","kgseq"]:
    rows=compare_suite(pred_dir,methods,baseline,"f1","te")
    print(f"\n=== vs {baseline} (test macro-F1) ===")
    for r in rows:
        print(f"{r['method']:16s} diff={r['mean_diff']:+.4f} CI[{r['ci'][0]:+.4f},{r['ci'][1]:+.4f}] boot_p={r['boot_p']:.4f} perm_p={r['perm_p']:.4f} holm_p={r['holm_p']:.4f}")
    Path(pred_dir,f"stats_vs_{baseline}.json").write_text(json.dumps(rows,indent=2))
