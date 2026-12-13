import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import json
import numpy as np
from scipy import stats as sst

OUT_DIR = os.path.join(os.environ.get("OUT_DIR", "out"), "e6_harness")
PROTOS = ["cross40"] + [f"loeo_E0{k}" for k in range(1, 5)]
FRESH = ["S29", "S30", "S39", "S40"]

def boot_ci_subj(d, subj, n=10000, seed=0):
    rng = np.random.default_rng(seed); S = sorted(set(subj))
    sums = np.array([d[subj == s].sum() for s in S]); cnts = np.array([(subj == s).sum() for s in S])
    idx = rng.integers(0, len(S), (n, len(S)))
    m = sums[idx].sum(1) / cnts[idx].sum(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]

def flip_sums(x):
    s = np.zeros(1)
    for v in x:
        s = np.concatenate([s + v, s - v])
    return s

def sign_flip_p(x):
    x = np.asarray(x, np.float64); obs = abs(x.sum()); tol = 1e-9 * max(1.0, np.abs(x).sum())
    h = len(x) // 2; A = flip_sums(x[:h]); B = np.sort(flip_sums(x[h:]))
    hi = len(B) - np.searchsorted(B, obs - tol - A, side="left")
    lo = np.searchsorted(B, -obs + tol - A, side="right")
    return float((hi.sum() + lo.sum()) / (len(A) * len(B)))

def compare(a, b, subj):
    d = (b - a).astype(np.float64); S = sorted(set(subj)); sm = np.array([d[subj == s].mean() for s in S])
    tci = sst.t.interval(0.95, len(sm) - 1, loc=sm.mean(), scale=sm.std(ddof=1) / np.sqrt(len(sm)))
    return {"a_mean": float(a.mean()), "b_mean": float(b.mean()), "diff_mean": float(d.mean()),
            "ci95_subject_bootstrap": boot_ci_subj(d, subj), "t_interval95_subject_means": [float(tci[0]), float(tci[1])],
            "sign_flip_p_exact": sign_flip_p(sm), "n_subj": len(S), "n_subj_b_better": int((sm < 0).sum())}

def load():
    Z = {P: dict(np.load(f"{OUT_DIR}/results/e6_{P}.npz")) for P in PROTOS}
    seq = {}
    for P, z in Z.items():
        s = {k[6:]: v.mean(-1) for k, v in z.items() if k.startswith("frame|") and "_nodet" not in k}
        s.update({k[4:]: v for k, v in z.items() if k.startswith("seq|")})
        s["subj"] = z["subj"]; seq[P] = s
    pooled = {k: np.concatenate([seq[P][k] for P in PROTOS[1:]]) for k in seq["loeo_E01"]}
    seq["loeo_pooled"] = pooled
    c = seq["cross40"]; m = np.isin(c["subj"], FRESH)
    seq["cross40_fresh"] = {k: v[m] for k, v in c.items()}
    return Z, seq

def main():
    Z, seq = load()
    out = {"meta": {"bootstrap": "subject cluster, 10000, seed 0", "sign_flip": "exact, two-sided, subject means, float64",
                    "holm_primary": ["P1 cross40 blackout75 ours vs RGB", "P2 cross40 dark ours vs RGB",
                                     "P3 loeo_pooled blackout75 ours vs RGB", "P4 loeo_pooled clean ours vs RGB"],
                    "primary_source": "plan says 4 primary hypotheses without listing; chosen by this script, before running"}}
    prim = [("cross40", "blackout75"), ("cross40", "dark"), ("loeo_pooled", "blackout75"), ("loeo_pooled", "clean")]
    pr = []
    for P, c in prim:
        s = seq[P]; pr.append(compare(s[f"{c}|RGB"], s[f"{c}|ours"], s["subj"]))
    p = np.array([r["sign_flip_p_exact"] for r in pr]); o = np.argsort(p); adj = np.zeros(4); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (4 - r) * p[i])); adj[i] = run
    out["primary"] = {f"P{i + 1} {P} {c} ours-RGB": {**pr[i], "holm_p": float(adj[i])} for i, (P, c) in enumerate(prim)}
    out["actual_blocked_fraction"] = {P: {c: float(Z[P][f"mask|{c}"].mean()) for c in ["blackout25", "blackout50", "blackout75"]} for P in PROTOS}
    out["actual_blocked_fraction"]["cross40+loeo_note"] = "blackout75 targets 75%; s3.blackout_mask stops after the first segment that crosses the target"
    sec = {}
    for P in ["cross40", "cross40_fresh", "loeo_pooled"] + PROTOS[1:]:
        s = seq[P]; subj = s["subj"]; r = {}
        conds = ["clean", "occluded", "dark", "blackout25", "blackout50", "blackout75", "blackout100"]
        for c in conds:
            for b in ["RGB", "radar_only", "interp2d_kp+RGB", "interp3d_RGBpred", "hard_switch", "average_RGB_radar",
                      "router_seq", "router_causal"]:
                r[f"{c} | ours vs {b} (diff = ours - {b})"] = compare(s[f"{c}|{b}"], s[f"{c}|ours"], subj)
        for c in ["clean", "dark", "blackout75"]:
            for k in ["time_shift49", "partner_subject", "next_action", "zero"]:
                r[f"shuffle {c} | {k} - own"] = compare(s[f"shuffle|{c}|own"], s[f"shuffle|{c}|{k}"], subj)
                r[f"shuffle {c} | {k} - RGB"] = compare(s[f"{c}|RGB"], s[f"shuffle|{c}|{k}"], subj)
        curve = {}
        for fr in [f"{x:.1f}" for x in np.arange(0, 1.01, 0.1)]:
            a, b = s[f"curve{fr}|RGB"], s[f"curve{fr}|ours"]
            curve[fr] = {"RGB": float(a.mean()), "RGB_ci95": boot_ci_subj(a, subj), "ours": float(b.mean()),
                         "ours_ci95": boot_ci_subj(b, subj), "diff": float((b - a).mean()), "diff_ci95": boot_ci_subj(b - a, subj)}
        r["degradation_curve"] = curve
        for nm in [f"{x}+blackout{f}" for x in ("dark", "occluded") for f in (25, 50, 75)] + [f"seglen{L}" for L in (1, 3, 10, 20, 50)]:
            r[f"{nm} | ours vs RGB"] = compare(s[f"{nm}|RGB"], s[f"{nm}|ours"], subj)
        r["radar_only_mpjpe"] = float(s["-|radar_only"].mean()); r["radar_only_ci95"] = boot_ci_subj(s["-|radar_only"], subj)
        sec[P] = r
    out["secondary"] = sec
    json.dump(out, open(f"{OUT_DIR}/results/e6_stats.json", "w"), indent=1)
    for k, v in out["primary"].items():
        print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()})
    print(json.dumps(out["actual_blocked_fraction"]))

if __name__ == "__main__":
    main()
