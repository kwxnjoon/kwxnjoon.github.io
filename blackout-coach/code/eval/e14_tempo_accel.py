import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import glob, json, os, sys
sys.dont_write_bytecode = True
from multiprocessing import Pool
import numpy as np
import step9_scaleup_crossenv as s9
s3 = s9.s3
s3.OUT_DIR = s3.CACHE = "/nonexistent_guard"
import step6_wifi_signal_processing as s6
import step7_per_rep_coaching as s7
s6.OUT = s7.OUT = "/nonexistent_guard"

OUT_DIR = os.path.join(os.environ.get("OUT_DIR", "out"), "e14_tempo_accel")
PRED = os.path.join(os.environ.get("OUT_DIR", "out"), "scaleup_crossenv/results")
CONDS = ["clean", "dark", "blackout75"]

def tempo_one(seq_dir):
    r = s6.process(seq_dir)
    return r["name"], r["tempo"]["new"]

def within(p, ref):
    return bool(np.isfinite(p) and abs(p - ref) / ref < 0.1)

def main():
    seqs = sorted(glob.glob(f"{s3.ROOT}/E0[1-4]/S*/A*"))
    assert len(seqs) == 1080
    with Pool(32) as pool:
        T = dict(pool.map(tempo_one, seqs, chunksize=4))
    z = np.load(f"{PRED}/preds_s9_cross40_mmw.npz"); ps = np.load(f"{PRED}/perseq_s9_cross40_mmw.npz")
    names = list(ps["seq"])
    out = {"rule": "step6 tempo_metrics, within 10% of GT period, periodic = GT autocorrelation > AC_MIN"}

    per = [(n, T[n]) for n in T if np.isfinite(T[n][0][0]) and T[n][0][1] > s6.AC_MIN]
    out["wifi_all_1080_periodic"] = {"n": len(per), "within_10pct": float(np.mean([within(t[1][0], t[0][0]) for _, t in per]))}

    fs = s7.FS_FRAME / s7.STRIDE
    rows = {f"{m}|{c}": [] for c in CONDS for m in ("RGB", "RGB+RF")}
    rows["RF only|-"] = []; wifi = []
    for i, n in enumerate(names):
        ref, ac = T[n][0]
        if not (np.isfinite(ref) and ac > s6.AC_MIN):
            continue
        wifi.append(within(T[n][1][0], ref))
        for k in rows:
            p = z[k][i]
            per_p, _ = s6.first_peak_period(s6.pca_first(p.reshape(len(p), -1).T, 1)[0], fs)
            rows[k].append(within(per_p, ref))
    out["cross40_test_periodic_n"] = len(wifi)
    out["cross40_tempo_within_10pct"] = {"WiFi": float(np.mean(wifi)), **{k: float(np.mean(v)) for k, v in rows.items()}}

    G = z["gt"]
    acc = {}
    for k in list(rows):
        P = z[k]
        acc[k] = float(1000 * np.mean([np.linalg.norm(np.diff(p, 2, 0) - np.diff(g, 2, 0), axis=-1).mean() for p, g in zip(P, G)]))
    out["cross40_accel_err_mm_per_step2"] = acc
    json.dump(out, open(f"{OUT_DIR}/e14_results.json", "w"), indent=1)
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
