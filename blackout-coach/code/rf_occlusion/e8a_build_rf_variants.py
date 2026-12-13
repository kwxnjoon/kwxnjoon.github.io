import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import glob, json, os, sys, zlib
sys.dont_write_bytecode = True
from multiprocessing import Pool
import numpy as np
import step9_scaleup_crossenv as s9
s3 = s9.s3
s3.OUT_DIR = s3.CACHE = "/nonexistent_guard"

OUT_DIR = os.path.join(os.environ.get("OUT_DIR", "out"), "e8_rf_occlusion")
CACHE = f"{OUT_DIR}/cache"
VARIANTS = ["clean", "lower_del", "upper_del", "empty", "drop25", "drop50", "drop75", "drop90", "clutter", "drop50_clutter"]
LO = np.array([r[0] for r in s3.MMW_RANGE]); HI = np.array([r[1] for r in s3.MMW_RANGE])

def feat_from_points(frame_pts, frames, stride):
    feats = []
    for f in frames:
        pts = [frame_pts[i] for i in range(f, min(f + stride, 298))]
        p = np.concatenate(pts) if pts else np.zeros((0, 5))
        cnt, _ = np.histogramdd(p[:, :3], bins=s3.MMW_BINS, range=s3.MMW_RANGE)
        dop, _ = np.histogramdd(p[:, :3], bins=s3.MMW_BINS, range=s3.MMW_RANGE, weights=p[:, 4])
        if len(p):
            stats = np.r_[len(p), p[:, :3].mean(0), p[:, :3].std(0), np.abs(p[:, 4]).mean(), p[:, 3].mean()]
        else:
            stats = np.zeros(9)
        feats.append(np.r_[cnt.ravel(), dop.ravel(), stats])
    return np.stack(feats)

def clutter(p, k, rng):
    if k == 0 or len(p) == 0:
        return p
    xyz = LO + (HI - LO) * rng.random((k, 3))
    src = p[rng.integers(0, len(p), k)]
    return np.concatenate([p, np.c_[xyz, src[:, 3:5]]])

def build(name):
    out = f"{CACHE}/{name}.npz"
    seq = name.replace("_", "/")
    frames = np.load(f"{s3.KP_DIR}/{name}.npz")["frames"]; stride = frames[1] - frames[0]
    raw = {i: np.fromfile(f"{s3.ROOT}/{seq}/mmwave/frame{i:03d}.bin", dtype=np.float64).reshape(-1, 5) for i in range(1, 298)}
    allp = np.concatenate(list(raw.values()))
    inbox = np.all((allp[:, :3] >= LO) & (allp[:, :3] <= HI), 1)
    med = float(np.median(allp[inbox, 2]))
    base = zlib.crc32(name.encode())
    res, diag = {}, {"median_vertical_inbox": med, "n_points": int(len(allp)), "inbox_frac": float(inbox.mean())}
    for vi, v in enumerate(VARIANTS):
        rng = np.random.default_rng(base + vi)
        if v == "clean":
            fp = raw
        elif v == "lower_del":
            fp = {i: p[p[:, 2] < med] for i, p in raw.items()}
        elif v == "upper_del":
            fp = {i: p[p[:, 2] >= med] for i, p in raw.items()}
        elif v == "empty":
            fp = {i: np.zeros((0, 5)) for i in raw}
        elif v.startswith("drop") and "clutter" not in v:
            q = int(v[4:]) / 100
            fp = {i: p[rng.random(len(p)) >= q] for i, p in raw.items()}
        elif v == "clutter":
            fp = {i: clutter(p, len(p), rng) for i, p in raw.items()}
        else:
            fp = {i: clutter(p[rng.random(len(p)) >= 0.5], len(p), rng) for i, p in raw.items()}
        res[v] = feat_from_points(fp, frames, stride).astype(np.float32)
    ref = np.load(f"{s9.CACHE}/{name}.npz")["mmw"]
    assert res["clean"].tobytes() == ref.tobytes(), name

    gt = np.load(f"{s3.ROOT}/{seq}/ground_truth.npy")[frames - 1]
    rz = []
    for f in frames:
        p = np.concatenate([raw[i] for i in range(f, min(f + stride, 298))])
        m = np.all((p[:, :3] >= LO) & (p[:, :3] <= HI), 1)
        rz.append(p[m, 2].mean() if m.any() else np.nan)
    rz = np.array(rz); hz = -gt[..., 1].mean(1); ok = np.isfinite(rz)
    diag["corr_radarz_gtheight"] = float(np.corrcoef(rz[ok], hz[ok])[0, 1]) if ok.sum() > 3 and hz[ok].std() > 0 else None
    for v in VARIANTS:
        diag[f"inbox_count_ratio|{v}"] = float(res[v][:, :480].sum() / max(res["clean"][:, :480].sum(), 1))
    tmp = f"{CACHE}/{name}.tmp.npz"
    np.savez_compressed(tmp, **res); os.replace(tmp, out)
    return name, diag

if __name__ == "__main__":
    names = sorted(os.path.basename(p)[:-4] for p in glob.glob(f"{s9.CACHE}/E0[1-4]_S*_A*[0-9].npz"))
    assert len(names) == 1080
    with Pool(32) as pool:
        out = dict(pool.map(build, names, chunksize=4))
    act = {}
    for n, d in out.items():
        if d["corr_radarz_gtheight"] is not None:
            act.setdefault(n.split("_")[2], []).append(d["corr_radarz_gtheight"])
    summ = {"n": len(out), "clean_bitwise_equal_to_s9_cache": True,
            "corr_radarz_gtheight_median_all": float(np.median([c for l in act.values() for c in l])),
            "corr_radarz_gtheight_median_per_action": {a: float(np.median(l)) for a, l in sorted(act.items())},
            "inbox_count_ratio_mean": {v: float(np.mean([d[f"inbox_count_ratio|{v}"] for d in out.values()])) for v in VARIANTS},
            "median_vertical_inbox_mean": float(np.mean([d["median_vertical_inbox"] for d in out.values()]))}
    json.dump({"summary": summ, "per_seq": out}, open(f"{OUT_DIR}/results/e8a_build_diag.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))
