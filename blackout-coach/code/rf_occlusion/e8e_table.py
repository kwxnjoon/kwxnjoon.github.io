import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import json
import numpy as np
OUT_DIR = os.path.join(os.environ.get("OUT_DIR", "out"), "e8_rf_occlusion")
o = json.load(open(f"{OUT_DIR}/results/e8b_orig.json")); a = json.load(open(f"{OUT_DIR}/results/e8b_aug.json")); s = json.load(open(f"{OUT_DIR}/results/e8d_stats.json"))
C = ["clean", "rf_blackout25", "rf_blackout50", "rf_blackout75", "rf_blackout100", "rf_lower_del50", "rf_lower_del100", "rf_upper_del100",
     "rf_drop50", "rf_drop90", "rf_clutter", "rf_drop50_clutter", "CAM-dark", "CAM-blackout75", "CAM-blackout100", "CAM-dark+rf_empty100",
     "CAM-blackout50+rf_blackout50_indep", "CAM-blackout75+rf_blackout75_same"]
print("cross40: cond | RGB | RF | ours orig (d vs RGB, CI) | ours aug (d vs RGB, CI) | aug-orig CI | lower RGB/orig/aug | corr blocked/visible orig | aug")
for c in C:
    r, q = o["cross40"]["results"][c], a["cross40"]["results"][c]
    so = s["orig|cross40"][f"{c} | mpjpe | ours vs RGB"]; sa = s["aug|cross40"][f"{c} | mpjpe | aug ours vs RGB"]; d = s["aug|cross40"][f"{c} | mpjpe | aug vs orig ours"]
    f = lambda x: f"[{x[0]:+.1f},{x[1]:+.1f}]"
    cb = lambda x: f"{x.get('corr_mm_rf_blocked', float('nan')):.1f}/{x.get('corr_mm_rf_visible', float('nan')):.1f} all {x['corr_mm_all']:.1f}"
    print(f"{c} | {r['rgb']['mpjpe']:.1f} | {r['rf']['mpjpe']:.1f} | {r['ours']['mpjpe']:.1f} ({so['diff_mean']:+.1f} {f(so['ci95_subject_bootstrap'])} p{so['sign_flip_p_exact']:.3f}) | "
          f"{q['ours']['mpjpe']:.1f} ({sa['diff_mean']:+.1f} {f(sa['ci95_subject_bootstrap'])}) | {d['diff_mean']:+.1f} {f(d['ci95_subject_bootstrap'])} | "
          f"{r['rgb']['lower']:.1f}/{r['ours']['lower']:.1f}/{q['ours']['lower']:.1f} | {cb(r)} | {cb(q)}")
print("loeo pooled (orig): cond | RGB | RF | ours | diff CI | n_subj ours better")
for c in C:
    x = s["orig|loeo_pooled"][f"{c} | mpjpe | ours vs RGB"]; rf = s["orig|loeo_pooled"][f"{c} | mpjpe | ours vs RF only"]
    print(f"{c} | {x['a_mean']:.1f} | {rf['a_mean']:.1f} | {x['b_mean']:.1f} | {x['diff_mean']:+.1f} [{x['ci95_subject_bootstrap'][0]:+.1f},{x['ci95_subject_bootstrap'][1]:+.1f}] | {x['n_subj_b_better']}/{x['n_subj']}")
