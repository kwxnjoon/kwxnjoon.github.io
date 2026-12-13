import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import json, sys
sys.dont_write_bytecode = True
import numpy as np
from step10b_ci import boot_ci, boot_ci_subj, mpjpe_seq
OLD = os.path.join(os.environ.get("OUT_DIR", "out"), "scaleup_crossenv/results")
OUT_DIR = os.path.join(os.environ.get("OUT_DIR", "out"), "e5_causal")
zo, zc = np.load(f"{OLD}/preds_s9_cross40_mmw.npz"), np.load(f"{OUT_DIR}/results/preds_s11_cross40_mmw_causal.npz")
po, pc = np.load(f"{OLD}/perseq_s9_cross40_mmw.npz"), np.load(f"{OUT_DIR}/results/perseq_s11_cross40_mmw_causal.npz")
assert (po["seq"] == pc["seq"]).all() and np.array_equal(zo["gt"], zc["gt"])
G, subj = zo["gt"], po["subj"]; out = {}
for k in ["RGB|clean", "RGB|dark", "RGB|blackout75", "RGB+RF|clean", "RGB+RF|dark", "RGB+RF|blackout75", "RF only|-"]:
    a, b = mpjpe_seq(zo[k], G), mpjpe_seq(zc[k], G); d = b - a
    out[k] = {"noncausal_s9": float(a.mean()), "causal_s11": float(b.mean()), "diff_mean": float(d.mean()),
              "ci95_seq": boot_ci(d), "ci95_subj": boot_ci_subj(d, subj)}
for c in ["clean", "dark", "blackout75"]:
    r, f = mpjpe_seq(zc[f"RGB|{c}"], G), mpjpe_seq(zc[f"RGB+RF|{c}"], G); d = f - r
    out[f"causal_fusion_minus_causal_RGB|{c}"] = {"diff_mean": float(d.mean()), "ci95_subj": boot_ci_subj(d, subj)}
out["note"] = "seed-ensemble predictions (3 seeds averaged); each radar step pools raw frames f..f+2 (0.2 s lookahead)"
json.dump(out, open(f"{OUT_DIR}/results/results_s11b_compare.json", "w"), indent=1)
print(json.dumps(out, indent=1))
