import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import glob, json, os
import numpy as np
N = os.path.join(os.environ.get("OUT_DIR", "out"), "scaleup_crossenv")
FRESH = ["S29", "S30", "S39", "S40"]

def boot_ci(d, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

def boot_ci_subj(d, subj, n=10000, seed=0):
    rng = np.random.default_rng(seed); S = sorted(set(subj))
    sums = np.array([d[subj == s].sum() for s in S]); cnts = np.array([(subj == s).sum() for s in S])
    idx = rng.integers(0, len(S), (n, len(S)))
    m = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

def mpjpe_seq(P, G):
    return 1000 * np.linalg.norm(P - G, axis=-1).mean((1, 2))

def stats(r, f, subj):
    d = f - r
    return {"RGB": float(r.mean()), "RGB+mmW": float(f.mean()), "diff_mean": float(d.mean()), "ci95_seq": boot_ci(d),
            "ci95_subj": boot_ci_subj(d, subj), "frac_seq_improved": float((d < 0).mean()),
            "n_subj_improved": f"{sum(d[subj == s].mean() < 0 for s in sorted(set(subj)))}/{len(set(subj))}"}

out = {}; pool = {}
for p in sorted(glob.glob(f"{N}/results/preds_s9_*_mmw.npz")):
    tag = os.path.basename(p)[6:-4]; z = np.load(p); ps = np.load(f"{N}/results/perseq_{tag}.npz")
    subj = ps["subj"]; G = z["gt"]; out[tag] = {}
    for c in ["clean", "dark", "blackout75"]:
        r, f = mpjpe_seq(z[f"RGB|{c}"], G), mpjpe_seq(z[f"RGB+RF|{c}"], G)
        out[tag][c] = {"all": stats(r, f, subj)}
        if "cross40" in tag:
            m = np.isin(subj, FRESH)
            out[tag][c]["fresh"] = stats(r[m], f[m], subj[m]); out[tag][c]["old4"] = stats(r[~m], f[~m], subj[~m])
        if "loeo" in tag:
            a = pool.setdefault(c, [[], [], []]); a[0].append(r); a[1].append(f); a[2].append(subj)
    out[tag]["RF_only_clean_mpjpe"] = float(mpjpe_seq(z["RF only|-"], G).mean())
if len(pool.get("clean", [[]])[0]) == 4:
    out["loeo_pooled"] = {c: stats(np.concatenate(a[0]), np.concatenate(a[1]), np.concatenate(a[2])) for c, a in pool.items()}
json.dump(out, open(f"{N}/results/results_s9b_ci.json", "w"), indent=1)
print(json.dumps(out, indent=1))
