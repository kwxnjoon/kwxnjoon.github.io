import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import glob, json, os, sys
sys.dont_write_bytecode = True
from multiprocessing import Pool
import numpy as np
import step9_scaleup_crossenv as s9
s3 = s9.s3
s3.OUT_DIR = s3.CACHE = "/nonexistent_guard"
OUT_DIR = os.path.join(os.environ.get("OUT_DIR", "out"), "e8_rf_occlusion")
LO = np.array([r[0] for r in s3.MMW_RANGE]); HI = np.array([r[1] for r in s3.MMW_RANGE])

def one(name):
    seq = name.replace("_", "/"); gt = np.load(f"{s3.ROOT}/{seq}/ground_truth.npy")
    P, J = [], []
    for i in range(1, 298, 6):
        p = np.fromfile(f"{s3.ROOT}/{seq}/mmwave/frame{i:03d}.bin", dtype=np.float64).reshape(-1, 5)
        p = p[np.all((p[:, :3] >= LO) & (p[:, :3] <= HI), 1)]
        if len(p):
            P.append(p[:, :3]); J.append(np.repeat(gt[i - 1][None], len(p), 0))
    if not P:
        return name, None
    P = np.concatenate(P); J = np.concatenate(J)
    out = {}
    for sv in (-1, 1):
        for sl in (-1, 1):

            q = np.c_[sl * P[:, 1], sv * P[:, 2], P[:, 0]]
            off = np.median(J.mean(1) - q, 0); q = q + off
            out[f"vert{'-' if sv < 0 else '+'}gty_lat{sl:+d}"] = float(np.linalg.norm(J - q[:, None], axis=-1).min(1).mean())
    return name, out

if __name__ == "__main__":
    names = sorted(os.path.basename(p)[:-4] for p in glob.glob(f"{s9.CACHE}/E0[1-4]_S*_A*[0-9].npz"))[::9]
    with Pool(32) as pool:
        r = dict(pool.map(one, names))
    r = {k: v for k, v in r.items() if v}
    keys = list(next(iter(r.values())).keys())
    best = {k: int(sum(min(v, key=v.get) == k for v in r.values())) for k in keys}
    summ = {"n_seq": len(r), "mean_nn_dist_m": {k: float(np.mean([v[k] for v in r.values()])) for k in keys}, "n_best": best}
    json.dump({"summary": summ, "per_seq": r}, open(f"{OUT_DIR}/results/e8a2_vertical_axis.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))
