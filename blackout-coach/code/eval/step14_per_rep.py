import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import argparse, glob, json, os, sys
sys.dont_write_bytecode = True
from multiprocessing import Pool
import numpy as np
import step9_scaleup_crossenv as s9
s3, s4 = s9.s3, s9.s4
s3.OUT_DIR = s3.CACHE = "/nonexistent_guard"
import step6_wifi_signal_processing as s6
import step7_per_rep_coaching as s7
s6.OUT = s7.OUT = "/nonexistent_guard"

OUT_DIR = os.path.join(os.environ.get("OUT_DIR", "out"), "e4_per_rep")
SRC = {"s9": (os.path.join(os.environ.get("OUT_DIR", "out"), "scaleup_crossenv/results"), "s9_{P}_mmw"),
       "s10": (os.path.join(os.environ.get("OUT_DIR", "out"), "e1_centered/results"), "s10_{P}_mmwc")}
PROTOS = ["cross40"] + [f"loeo_E0{k}" for k in range(1, 5)]
LOWER_ACT = {6, 9, 10, 12, 15, 16, 19, 22, 23, 26}
CONDS = ["clean", "dark", "blackout75"]
SEG_CACHE = f"{OUT_DIR}/cache/segments_all1080.npz"

def boot_ci_subj(d, subj, n=10000, seed=0):
    d = np.asarray(d, float); subj = np.asarray(subj)
    if len(d) == 0:
        return None
    rng = np.random.default_rng(seed); S = sorted(set(subj))
    sums = np.array([d[subj == s].sum() for s in S]); cnts = np.array([(subj == s).sum() for s in S])
    idx = rng.integers(0, len(S), (n, len(S)))
    m = sums[idx].sum(1) / cnts[idx].sum(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]

def segments():
    if os.path.exists(SEG_CACHE):
        z = np.load(SEG_CACHE, allow_pickle=True); return z["seg"].item()
    seqs = sorted(os.path.basename(p)[:-4] for p in glob.glob(f"{s9.CACHE}/E0[1-4]_S*_A*[0-9].npz")); assert len(seqs) == 1080
    with Pool(32) as pool:
        res = pool.map(s7.wifi_and_gt_reps, [f"{s3.ROOT}/{s.replace('_', '/')}" for s in seqs])
    seg = {"_".join(d.split("/")[-3:]): (w, g, ac) for d, w, g, ac in res}
    os.makedirs(os.path.dirname(SEG_CACHE), exist_ok=True)
    np.savez(SEG_CACHE, seg=np.array(seg, dtype=object))
    return seg

def match(gwin, wwin):

    cen = np.array([(a + b) / 2 for a, b in wwin]) if wwin else np.zeros(0)
    out = []
    for a, b in gwin:
        ins = np.where((cen >= a) & (cen <= b))[0]
        out.append(int(ins[np.argmin(np.abs(cen[ins] - (a + b) / 2))]) if len(ins) else -1)
    return out

def rom_pairs(pred, gt, gwin, wwin, mi):
    ka, kg = s4.knee_angles(pred), s4.knee_angles(gt); rom, asym = [], []
    for (a, b), j in zip(gwin, mi):
        if j < 0:
            continue
        c, d = wwin[j]
        rp, rg = np.ptp(ka[c:d + 1], 0), np.ptp(kg[a:b + 1], 0)
        rom.append(np.abs(rp - rg).mean()); asym.append(abs((rp[0] - rp[1]) - (rg[0] - rg[1])))
    return rom, asym

def pose_windows(p):
    T = len(p)
    return s7.rep_windows(s7.peaks_from_signal(s6.pca_first(p.reshape(T, -1).T, 1)[0], s7.FS_FRAME / s7.STRIDE))

def eval_protocol(P, src, seg):
    d, pat = SRC[src]; tag = pat.format(P=P)
    z = np.load(f"{d}/preds_{tag}.npz"); ps = np.load(f"{d}/perseq_{tag}.npz")
    seqs, subj = list(ps["seq"]), np.array(ps["subj"]); G = z["gt"]; T = G.shape[1]
    rows = []
    for i, s in enumerate(seqs):
        w, g, ac = seg[s]
        if w is None or not ac > s6.AC_MIN:
            continue
        wwin, gwin = s7.rep_windows(s7.to_steps(w, T)), s7.rep_windows(s7.to_steps(g, T))
        low = int(s.split("_")[2][1:]) in LOWER_ACT
        mi_w = match(gwin, wwin)
        for c in CONDS:
            for m, key in [("RGB", f"RGB|{c}"), ("ours", f"RGB+RF|{c}"), ("radar_only", "RF only|-")]:
                p = z[key][i]; pw = pose_windows(p)
                r = {"seq": s, "subj": subj[i], "cond": c, "model": m, "lower": low, "n_gt": len(gwin),
                     "count_err_wifi": abs(len(wwin) - len(gwin)), "count_err_pose": abs(len(pw) - len(gwin)),
                     "match_wifi": [x >= 0 for x in mi_w], "match_pose": [x >= 0 for x in match(gwin, pw)]}
                r["rom_err"], r["asym_err"] = rom_pairs(p, G[i], gwin, wwin, mi_w) if low else ([], [])
                rows.append(r)
    return rows

def summarise(rows):
    out = {}
    for c in CONDS:
        for m in ["RGB", "ours", "radar_only"]:
            R = [r for r in rows if r["cond"] == c and r["model"] == m]
            if not R:
                continue
            sj = np.array([r["subj"] for r in R]); res = {"n_periodic_seq": len(R), "n_lower_seq": int(sum(r["lower"] for r in R))}
            for k in ["count_err_wifi", "count_err_pose"]:
                v = np.array([r[k] for r in R], float); res[k] = float(v.mean()); res[k + "_ci95"] = boot_ci_subj(v, sj)
                lv = np.array([r["lower"] for r in R]); res[k + "_lower"] = float(v[lv].mean()) if lv.any() else None
            for k in ["match_wifi", "match_pose"]:
                v = np.array([x for r in R for x in r[k]], float); vs = np.array([r["subj"] for r in R for _ in r[k]])
                res[k + "_rate"] = float(v.mean()); res[k + "_rate_ci95"] = boot_ci_subj(v, vs); res["n_gt_reps"] = int(len(v))
            for k in ["rom_err", "asym_err"]:
                v = np.array([x for r in R for x in r[k]], float); vs = np.array([r["subj"] for r in R for _ in r[k]])
                res[k + "_deg"] = float(v.mean()) if len(v) else None; res[k + "_ci95"] = boot_ci_subj(v, vs); res[f"n_{k}_reps"] = int(len(v))
            out[f"{c} | {m}"] = res
        a = [x for r in rows if r["cond"] == c and r["model"] == "RGB" for x in r["rom_err"]]
        b = [x for r in rows if r["cond"] == c and r["model"] == "ours" for x in r["rom_err"]]
        vs = [r["subj"] for r in rows if r["cond"] == c and r["model"] == "ours" for _ in r["rom_err"]]
        if b:
            dd = np.array(b) - np.array(a)
            out[f"{c} | rom_err ours - RGB"] = {"diff_deg": float(dd.mean()), "ci95": boot_ci_subj(dd, vs)}
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", choices=list(SRC), default="s9"); args = ap.parse_args()
    seg = segments()
    allrows = {P: eval_protocol(P, args.src, seg) for P in PROTOS}
    out = {"meta": {"source": SRC[args.src][0] + "/preds_" + SRC[args.src][1], "lower_actions": sorted(LOWER_ACT),
                    "n_sequences_with_segments": len(seg)}}
    for P, rows in allrows.items():
        out[P] = summarise(rows)
    out["loeo_pooled"] = summarise([r for P in PROTOS[1:] for r in allrows[P]])
    m = lambda r: r["subj"] in s9.FRESH
    out["cross40_fresh"] = summarise([r for r in allrows["cross40"] if m(r)])
    json.dump(out, open(f"{OUT_DIR}/results/e4_per_rep_{args.src}.json", "w"), indent=1)
    for P in ["cross40", "loeo_pooled"]:
        for k, v in out[P].items():
            print(P, k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items() if not a.endswith("ci95")})

if __name__ == "__main__":
    main()
