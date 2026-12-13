import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import glob, json, os, sys
sys.dont_write_bytecode = True
from multiprocessing import Pool
import numpy as np
G = os.path.join(os.environ.get("OUT_DIR", "out"), "rgb_wifi_gated")
import step3_gated_fusion as s3
s3.OUT_DIR = s3.CACHE = "/nonexistent_guard"
OLD_CACHE = os.environ.get("CACHE_DIR", os.path.join(os.environ.get("OUT_DIR", "out"), "scaleup_crossenv", "cache"))
OUT_DIR = os.path.join(os.environ.get("OUT_DIR", "out"), "e1_centered")
CACHE = f"{OUT_DIR}/cache_centered"
HALF = [(hi - lo) / 2 for lo, hi in s3.MMW_RANGE]
C_RANGE = [(-h, h) for h in HALF]

def load_frames(seq):
    return [np.fromfile(f"{s3.ROOT}/{seq}/mmwave/frame{i:03d}.bin", dtype=np.float64).reshape(-1, 5) for i in range(1, 298)]

def feats(raw, frames, stride, center, rng_box):

    out = []
    for f in frames:
        pts = [raw[i - 1] for i in range(f, min(f + stride, 298))]
        p = np.concatenate(pts) if pts else np.zeros((0, 5))
        if center is not None:
            p = p.copy(); p[:, :3] = p[:, :3] - center
        cnt, _ = np.histogramdd(p[:, :3], bins=s3.MMW_BINS, range=rng_box)
        dop, _ = np.histogramdd(p[:, :3], bins=s3.MMW_BINS, range=rng_box, weights=p[:, 4])
        if len(p):
            stats = np.r_[len(p), p[:, :3].mean(0), p[:, :3].std(0), np.abs(p[:, 4]).mean(), p[:, 3].mean()]
        else:
            stats = np.zeros(9)
        out.append(np.r_[cnt.ravel(), dop.ravel(), stats])
    return np.stack(out)

def inside(p, box):
    m = np.ones(len(p), bool)
    for a, (lo, hi) in enumerate(box):
        m &= (p[:, a] >= lo) & (p[:, a] <= hi)
    return int(m.sum())

def build(kp_path):
    name = os.path.basename(kp_path)[:-4]; seq = name.replace("_", "/")
    frames = np.load(kp_path)["frames"]; stride = frames[1] - frames[0]
    raw = load_frames(seq); allp = np.concatenate(raw)
    med = np.median(allp[:, :3], 0)

    used = np.concatenate([raw[i - 1] for f in frames for i in range(f, min(f + stride, 298))])
    info = {"name": name, "median": med.tolist(), "n_used": len(used),
            "in_before": inside(used[:, :3], s3.MMW_RANGE), "in_after": inside(used[:, :3] - med, C_RANGE)}
    out = f"{CACHE}/{name}.npz"
    if not os.path.exists(out):
        tmp = f"{CACHE}/{name}.tmp.npz"
        np.savez(tmp, mmwc=feats(raw, frames, stride, med, C_RANGE).astype(np.float32), median=med)
        os.replace(tmp, out)
    return info

def sanity(kp_path):
    name = os.path.basename(kp_path)[:-4]; seq = name.replace("_", "/")
    frames = np.load(kp_path)["frames"]
    m = feats(load_frames(seq), frames, frames[1] - frames[0], None, s3.MMW_RANGE).astype(np.float32)
    return name, m.tobytes() == np.load(f"{OLD_CACHE}/{name}.npz")["mmw"].tobytes()

if __name__ == "__main__":
    kps = sorted(glob.glob(f"{s3.KP_DIR}/E0[1-4]_*.npz")); assert len(kps) == 1080
    probe = [p for p in kps if os.path.basename(p) in ("E01_S01_A01.npz", "E03_S25_A14.npz", "E04_S38_A27.npz")]
    with Pool(3) as pool:
        san = dict(pool.map(sanity, probe))
    print("sanity bit-exact", san, flush=True); assert all(san.values())
    with Pool(32) as pool:
        infos = pool.map(build, kps, chunksize=4)
    rep = {"sanity_uncentered_bitexact": san, "centered_box": C_RANGE, "orig_box": s3.MMW_RANGE, "per_env": {}}
    for env in ["E01", "E02", "E03", "E04"]:
        I = [i for i in infos if i["name"].startswith(env)]; n = sum(i["n_used"] for i in I)
        rep["per_env"][env] = {"n_seq": len(I), "inbox_frac_before": sum(i["in_before"] for i in I) / n,
                               "inbox_frac_after": sum(i["in_after"] for i in I) / n,
                               "median_mean_xyz": np.mean([i["median"] for i in I], 0).tolist()}
    json.dump(rep, open(f"{OUT_DIR}/results/centered_check.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))
