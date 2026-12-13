import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import glob, json, os
OUT_DIR = os.path.join(os.environ.get("OUT_DIR", "out"), "e11_rf_aug")
runs = {}
for f in sorted(glob.glob(f"{OUT_DIR}/logs/e11*_seed*.log")):
    r = json.loads(open(f).read().strip().splitlines()[-1])
    st = r["aug_stats"]
    runs[os.path.basename(f)[:-4]] = dict(best_val=r["best_val"], aug_stats=st, aug_frac=st["n_aug"] / st["n_calls"],
                                          blocked_frac=st["blocked_steps"] / st["steps"], time_s=r["time_s"])
summ = {}
for tag in ["e11v1", "e11v2"]:
    for P in ["cross40", "loeo_E01", "loeo_E02", "loeo_E03", "loeo_E04"]:
        v = [runs[k]["best_val"] for k in runs if k.startswith(f"{tag}_{P}_")]
        if v: summ[f"{tag}_{P}"] = dict(n=len(v), mean_best_val=sum(v) / len(v), best_vals=v)
json.dump(dict(runs=runs, per_protocol=summ,
               e8_reference_cross40_seed0_best_val=54.87196333706379,
               e8_reference_source=os.path.join(os.environ.get("OUT_DIR", "out"), "e8_rf_occlusion/logs/e8c_seed0.log")),
          open(f"{OUT_DIR}/results/e11_train_summary.json", "w"), indent=1)
for k, r in runs.items(): print(f"{k:28s} {r['best_val']:.3f} aug_frac {r['aug_frac']:.3f}")
for k, s in summ.items(): print(k, round(s["mean_best_val"], 3))
