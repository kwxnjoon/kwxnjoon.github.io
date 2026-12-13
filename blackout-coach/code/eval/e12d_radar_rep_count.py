import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import json, os, sys
sys.dont_write_bytecode = True
from multiprocessing import Pool
import numpy as np
import step9_scaleup_crossenv as s9
s3, s4 = s9.s3, s9.s4
s3.OUT_DIR = s3.CACHE = "/nonexistent_guard"
import step6_wifi_signal_processing as s6
import step7_per_rep_coaching as s7
s6.OUT = s7.OUT = "/nonexistent_guard"
import step14_per_rep as e4
e4.OUT_DIR = "/nonexistent_guard"

OUT_DIR = os.path.join(os.environ.get("OUT_DIR", "out"), "e12_trust_modality")
SEG = os.path.join(os.environ.get("OUT_DIR", "out"), "e4_per_rep/cache/segments_all1080.npz")
S9R = os.path.join(os.environ.get("OUT_DIR", "out"), "scaleup_crossenv/results")
ATT = os.path.join(os.environ.get("OUT_DIR", "out"), "e10_rf_realistic/cache_att")
FS = s7.FS_FRAME

def radar_signals(seq):
    feats = []
    for i in range(1, 298):
        p = np.fromfile(f"{s3.ROOT}/{seq.replace('_', '/')}/mmwave/frame{i:03d}.bin", dtype=np.float64).reshape(-1, 5)
        dop, _ = np.histogramdd(p[:, :3], bins=s3.MMW_BINS, range=s3.MMW_RANGE, weights=p[:, 4])
        feats.append(np.r_[dop.ravel(), len(p), np.abs(p[:, 4]).mean() if len(p) else 0.0])
    f = np.stack(feats).T
    sig = {"dop_pca1": s6.pca_first(s3.zscore_t(f[:480]), 1)[0], "count": f[480], "mdop": f[481]}
    return seq, {k: s7.peaks_from_signal(v, FS) for k, v in sig.items()}

def main():
    seg = np.load(SEG, allow_pickle=True)["seg"].item()
    z = np.load(f"{S9R}/preds_s9_cross40_mmw.npz"); ps = np.load(f"{S9R}/perseq_s9_cross40_mmw.npz")
    seqs, subj = list(ps["seq"]), np.array(ps["subj"]); T = z["gt"].shape[1]
    per = [(i, s) for i, s in enumerate(seqs) if seg[s][0] is not None and seg[s][2] > s6.AC_MIN]
    with Pool(32) as pool:
        rad = dict(pool.map(radar_signals, [s for _, s in per]))
    rows = []
    for i, s in per:
        w, g, _ = seg[s]
        gw = s7.rep_windows(s7.to_steps(g, T)); n = len(gw)
        r = {"seq": s, "subj": subj[i], "n_gt": n, "wifi": abs(len(s7.rep_windows(s7.to_steps(w, T))) - n),
             "pose_RGB_clean": abs(len(e4.pose_windows(z["RGB|clean"][i])) - n)}
        for k, pk in rad[s].items():
            r[f"radar_{k}"] = abs(len(s7.rep_windows(s7.to_steps(pk, T))) - n)
            r[f"radar_{k}_found"] = pk is not None
        rows.append(r)
    sj = np.array([r["subj"] for r in rows])
    out = {"meta": {"n_periodic_seq": len(rows), "primary": "radar_dop_pca1", "protocol": "cross40 test",
                    "att_variant": "evaluated" if os.path.isdir(ATT) else f"skipped, {ATT} absent"}}
    for k in ["wifi", "pose_RGB_clean", "radar_dop_pca1", "radar_count", "radar_mdop"]:
        v = np.array([r[k] for r in rows], float)
        out[k] = {"count_err_mean": float(v.mean()), "count_err_median": float(np.median(v)),
                  "ci95_subj": e4.boot_ci_subj(v, sj)}
        if k.startswith("radar"):
            out[k]["frac_seq_peaks_found"] = float(np.mean([r[k + "_found"] for r in rows]))
    d = np.array([r["radar_dop_pca1"] - r["wifi"] for r in rows], float)
    out["radar_dop_pca1 - wifi"] = {"mean": float(d.mean()), "ci95_subj": e4.boot_ci_subj(d, sj)}
    ref = json.load(open(os.path.join(os.environ.get("OUT_DIR", "out"), "e4_per_rep/results/e4_per_rep_s9.json")))["cross40"]["clean | RGB"]
    out["check_vs_e4"] = {"wifi": [out["wifi"]["count_err_mean"], ref["count_err_wifi"]],
                          "pose": [out["pose_RGB_clean"]["count_err_mean"], ref["count_err_pose"]],
                          "n": [len(rows), ref["n_periodic_seq"]]}
    json.dump(out, open(f"{OUT_DIR}/results/e12d_radar_rep_count.json", "w"), indent=1)
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
