import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import json, sys
sys.dont_write_bytecode = True
import numpy as np

OUT_DIR = os.path.join(os.environ.get("OUT_DIR", "out"), "e12_trust_modality")
E10 = os.path.join(os.environ.get("OUT_DIR", "out"), "e10_rf_realistic/results")
PROTOS = ["cross40"] + [f"loeo_E0{k}" for k in range(1, 5)]
ROWS = {"both": "clean", "camera only": "rf_blackout100", "radar only": "CAM-blackout100", "neither": "CAM-blackout100+rf_blackout100"}
COLS = {"camera specialist": ("orig", "rgb"), "radar-only specialist": ("orig", "rf"), "ours orig": ("orig", "ours"),
        "ours aug1": ("aug1", "ours"), "ours aug2": ("aug2", "ours")}

J = {s: json.load(open(f"{E10}/e10b_{s}.json")) for s in ("orig", "aug1", "aug2")}

def val(s, c, k, grp):
    if grp == "cross40":
        return J[s]["cross40"]["results"][c][k]["mpjpe"]
    n = np.array([J[s][P]["n_test"] for P in PROTOS[1:]]); v = np.array([J[s][P]["results"][c][k]["mpjpe"] for P in PROTOS[1:]])
    return float((n * v).sum() / n.sum())

out = {"meta": {"source": [f"{E10}/e10b_{s}.json" for s in J], "rows": ROWS, "unit": "MPJPE mm, seed ensemble",
                "loeo_pooled": "sequence-weighted mean over loeo_E01..E04"}}
L = ["# E12b missing-modality table (MPJPE mm). Source: E10b results/e10b_{orig,aug1,aug2}.json", ""]
for grp in ("cross40", "loeo_pooled"):
    out[grp] = {r: {col: val(s, c, k, grp) for col, (s, k) in COLS.items()} for r, c in ROWS.items()}
    L += [f"## {grp}", "", "| available | " + " | ".join(COLS) + " |", "|---" * (len(COLS) + 1) + "|"]
    for r, v in out[grp].items():
        L.append(f"| {r} ({ROWS[r]}) | " + " | ".join(f"{x:.2f}" for x in v.values()) + " |")
    L.append("")
json.dump(out, open(f"{OUT_DIR}/results/e12b_missing_modality.json", "w"), indent=1)
open(f"{OUT_DIR}/results/e12b_missing_modality.md", "w").write("\n".join(L))
print("\n".join(L))
