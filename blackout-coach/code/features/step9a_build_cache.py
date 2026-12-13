import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import glob, json, os, sys
sys.dont_write_bytecode = True
from multiprocessing import Pool
import numpy as np
import scipy.io as sio
G = os.path.join(os.environ.get("OUT_DIR", "out"), "rgb_wifi_gated")
import step3_gated_fusion as s3
s3.OUT_DIR = s3.CACHE = "/nonexistent_guard"
N = os.path.join(os.environ.get("OUT_DIR", "out"), "scaleup_crossenv")
CACHE = os.environ.get("CACHE_DIR", f"{N}/cache")

def build_new(kp_path):
    name = os.path.basename(kp_path)[:-4]
    out = f"{CACHE}/{name}.npz"
    if os.path.exists(out):
        return out
    seq = name.replace("_", "/")
    d = np.load(kp_path)
    frames = d["frames"]
    kp = d["kp"].copy()
    kp[..., 0] = kp[..., 0] / 640.0 - 0.5
    kp[..., 1] = kp[..., 1] / 480.0 - 0.5
    gt = np.load(f"{s3.ROOT}/{seq}/ground_truth.npy")[frames - 1]
    gt = gt - gt[:, :1]
    mats = [sio.loadmat(f"{s3.ROOT}/{seq}/wifi-csi/frame{i:03d}.mat") for i in range(1, 298)]
    amp = s3.interp_nonfinite(np.concatenate([m["CSIamp"] for m in mats], -1))
    ph = np.concatenate([m["CSIphase"] for m in mats], -1)
    pd = ph[1:] - ph[:1]
    pd = np.concatenate([np.cos(pd), np.sin(pd)], 0).reshape(-1, ph.shape[-1])
    amp_z, pd_z = s3.zscore_t(amp), s3.zscore_t(pd)
    stride = frames[1] - frames[0]
    sl = [slice((f - 1) * 10, (f - 1 + stride) * 10) for f in frames]
    feats = {
        "amp": np.stack([amp_z[:, s].mean(-1) for s in sl]),
        "damp": np.stack([np.abs(np.diff(amp_z[:, s], axis=-1)).mean(-1) for s in sl]),
        "pdiff": np.stack([pd_z[:, s].mean(-1) for s in sl]),
        "mmw": s3.mmwave_features(seq, frames, stride),
    }
    tmp = f"{CACHE}/{name}.tmp.npz"
    np.savez(tmp, kp=kp.reshape(3, len(frames), -1).astype(np.float32), gt=gt.astype(np.float32),
             **{k: v.astype(np.float32) for k, v in feats.items()})
    os.replace(tmp, out)
    return out

def check(paths):
    rep = {"n": len(paths), "per_env": {}, "bitwise_vs_old": {"n": 0, "mismatch": []}, "nonfinite": [], "radar": {}}
    shapes = {"kp": (3, 99, 51), "gt": (99, 17, 3), "amp": (99, 342), "damp": (99, 342), "pdiff": (99, 456), "mmw": (99, 969)}
    rad = {}
    for p in paths:
        name = os.path.basename(p)[:-4]; env = name[:3]
        rep["per_env"][env] = rep["per_env"].get(env, 0) + 1
        z = np.load(p)
        for k, s in shapes.items():
            assert z[k].shape == s, (name, k, z[k].shape)
            if not np.isfinite(z[k]).all():
                rep["nonfinite"].append(f"{name}:{k}")
        assert np.abs(z["gt"][:, 0]).max() == 0
        old = f"{G}/cache/{name}.npz"
        if os.path.exists(old):
            o = np.load(old); rep["bitwise_vs_old"]["n"] += 1
            for k in shapes:
                if z[k].tobytes() != o[k].tobytes():
                    rep["bitwise_vs_old"]["mismatch"].append(f"{name}:{k}")
        m = z["mmw"]; tot = m[:, 960]
        r = rad.setdefault(env, [[], [], []])
        r[0].append(m[:, :480].sum(1).sum() / max(tot.sum(), 1)); r[1].append((tot == 0).mean()); r[2].append(m[tot > 0, 962].mean())
    for env, (a, b, c) in sorted(rad.items()):
        rep["radar"][env] = {"inbox_frac": float(np.mean(a)), "zero_point_step_frac": float(np.mean(b)), "mean_lateral_m": float(np.mean(c))}
    return rep

if __name__ == "__main__":
    kps = sorted(glob.glob(f"{s3.KP_DIR}/E0[1-4]_*.npz"))
    assert len(kps) == 1080
    probe = [p for p in kps if os.path.basename(p) in ("E01_S01_A01.npz", "E01_S05_A14.npz", "E01_S10_A27.npz")]
    with Pool(3) as pool:
        pool.map(build_new, probe)
    pr = check([f"{CACHE}/{os.path.basename(p)}" for p in probe])
    assert not pr["bitwise_vs_old"]["mismatch"], pr
    print("probe ok", flush=True)
    with Pool(16) as pool:
        paths = sorted(pool.imap_unordered(build_new, kps, chunksize=4))
    rep = check(paths)
    json.dump(rep, open(f"{N}/cache_check.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "nonfinite"}, indent=1), "nonfinite", len(rep["nonfinite"]))
