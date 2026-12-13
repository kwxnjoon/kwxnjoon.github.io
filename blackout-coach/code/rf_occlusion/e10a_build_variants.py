import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import glob, json, os, sys
sys.dont_write_bytecode = True
from multiprocessing import Pool
import numpy as np
E8 = os.path.join(os.environ.get("OUT_DIR", "out"), "e8_rf_occlusion")
E1 = os.path.join(os.environ.get("OUT_DIR", "out"), "e1_centered")
import e8a_build_rf_variants as e8a
import step10a_build_centered as e1a
s3, s9 = e8a.s3, e8a.s9
s3.OUT_DIR = s3.CACHE = "/nonexistent_guard"
e1a.s3.OUT_DIR = e1a.s3.CACHE = "/nonexistent_guard"

OUT_DIR = os.path.join(os.environ.get("OUT_DIR", "out"), "e10_rf_realistic")
ATT = [0, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 15, 20]
EXT = ([("yaw", d) for d in (0, 5, -5, 10, -10, 15, -15)] + [("pitch", d) for d in (5, -5, 10, -10)]
       + [("lat", d) for d in (0, 0.1, -0.1, 0.2, -0.2, 0.3, -0.3)] + [("dep", d) for d in (0.3, -0.3)])
FLOOR = None

def tag(x):
    s = f"{abs(x):g}".replace(".", "p")
    return s if x == 0 else ("p" if x > 0 else "m") + s

def akey(a): return "att" + tag(a)
def ekey(k, v): return k + (tag(v) if k in ("yaw", "pitch") else tag(round(v * 100)))

def load(name):
    seq = name.replace("_", "/")
    return {i: np.fromfile(f"{s3.ROOT}/{seq}/mmwave/frame{i:03d}.bin", dtype=np.float64).reshape(-1, 5) for i in range(1, 298)}

def diag(name):
    c3 = np.concatenate([p[:, 3] for p in load(name).values()]); c4 = np.concatenate([p[:, 4] for p in load(name).values()])
    return name, {"n": int(len(c3)), "c3_min": float(c3.min()), "c3_max": float(c3.max()), "c3_p50": float(np.median(c3)),
                  "c3_frac_at_min": float((c3 == c3.min()).mean()), "c4_min": float(c4.min()), "c4_max": float(c4.max()),
                  "c4_frac_neg": float((c4 < 0).mean())}

def perturb_ext(p, k, v):
    if k == "yaw" or k == "pitch":
        j = 1 if k == "yaw" else 2
        t = np.deg2rad(v); c, s = np.cos(t), np.sin(t)
        q = p.copy(); q[:, 0] = c * p[:, 0] - s * p[:, j]; q[:, j] = s * p[:, 0] + c * p[:, j]
        return q
    q = p.copy(); q[:, 1 if k == "lat" else 0] += v
    return q

def build(args):
    name, floor = args
    raw = load(name)
    frames = np.load(f"{s3.KP_DIR}/{name}.npz")["frames"]; stride = frames[1] - frames[0]
    med0 = np.median(np.concatenate(list(raw.values()))[:, :3], 0)
    fps, info = {}, {}
    n0 = sum(len(p) for p in raw.values())
    for a in ATT:
        fp = {}
        for i, p in raw.items():
            q = p[p[:, 3] - a >= floor].copy(); q[:, 3] -= a; fp[i] = q
        fps[akey(a)] = fp; info[f"keep|{akey(a)}"] = sum(len(p) for p in fp.values()) / max(n0, 1)
    for k, v in EXT:
        fps[ekey(k, v)] = {i: perturb_ext(p, k, v) for i, p in raw.items()}
    res, resc, empty_center = {}, {}, []
    for key, fp in fps.items():
        res[key] = e8a.feat_from_points(fp, frames, stride).astype(np.float32)
        allp = np.concatenate(list(fp.values()))
        if len(allp): med = np.median(allp[:, :3], 0)
        else: med = med0; empty_center.append(key)
        lst = [fp[i] for i in range(1, 298)]
        resc[key] = e1a.feats(lst, frames, stride, med, e1a.C_RANGE).astype(np.float32)
    chk = {"att0": res["att0"].tobytes() == np.load(f"{s9.CACHE}/{name}.npz")["mmw"].tobytes(),
           "yaw0": res["yaw0"].tobytes() == np.load(f"{s9.CACHE}/{name}.npz")["mmw"].tobytes(),
           "lat0": res["lat0"].tobytes() == np.load(f"{s9.CACHE}/{name}.npz")["mmw"].tobytes()}
    ref_c = np.load(f"{e1a.CACHE}/{name}.npz")["mmwc"].tobytes()
    chk.update({f"c_{k}": resc[k].tobytes() == ref_c for k in ("att0", "yaw0", "lat0")})
    for sub, d in (("cache_att", {k: v for k, v in res.items() if k.startswith("att")}),
                   ("cache_ext", {k: v for k, v in res.items() if not k.startswith("att")}),
                   ("cache_attc", {k: v for k, v in resc.items() if k.startswith("att")}),
                   ("cache_extc", {k: v for k, v in resc.items() if not k.startswith("att")})):
        tmp = f"{OUT_DIR}/{sub}/{name}.tmp.npz"; np.savez_compressed(tmp, **d); os.replace(tmp, f"{OUT_DIR}/{sub}/{name}.npz")
    return name, {"checks": chk, "n0": n0, "empty_center": empty_center, **info}

if __name__ == "__main__":
    names = sorted(os.path.basename(p)[:-4] for p in glob.glob(f"{s9.CACHE}/E0[1-4]_S*_A*[0-9].npz"))
    assert len(names) == 1080
    for sub in ("cache_att", "cache_ext", "cache_attc", "cache_extc"):
        os.makedirs(f"{OUT_DIR}/{sub}", exist_ok=True)
    with Pool(32) as pool:
        D = dict(pool.map(diag, names, chunksize=4))
    FLOOR = min(d["c3_min"] for d in D.values())
    mins = np.array([d["c3_min"] for d in D.values()])
    dsum = {"FLOOR": FLOOR, "n_seq": len(D), "n_points": int(sum(d["n"] for d in D.values())),
            "seq_min_quantiles_c3": {q: float(np.quantile(mins, q)) for q in (0, .01, .5, .99, 1)},
            "frac_seq_min_within_0p1_of_floor": float((mins - FLOOR <= 0.1).mean()),
            "c3_max_global": max(d["c3_max"] for d in D.values()), "c3_min_global": FLOOR,
            "c4_min_global": min(d["c4_min"] for d in D.values()), "c4_max_global": max(d["c4_max"] for d in D.values()),
            "c4_frac_neg_mean": float(np.mean([d["c4_frac_neg"] for d in D.values()])),
            "interpretation": "col3 = SNR-like dB value (positive, hard floor); interpretation unverified against TI/MM-Fi docs"}
    json.dump({"summary": dsum, "per_seq": D}, open(f"{OUT_DIR}/results/e10a_diag.json", "w"), indent=1)
    print(json.dumps(dsum, indent=1), flush=True)
    with Pool(32) as pool:
        B = dict(pool.map(build, [(n, FLOOR) for n in names], chunksize=2))
    ck = {k: int(sum(b["checks"][k] for b in B.values())) for k in next(iter(B.values()))["checks"]}
    keep = {akey(a): float(sum(b[f"keep|{akey(a)}"] * b["n0"] for b in B.values()) / sum(b["n0"] for b in B.values())) for a in ATT}
    kv = list(keep.values())
    per_seq_mono = sum(all(np.diff([b[f"keep|{akey(a)}"] for a in ATT]) <= 0) for b in B.values())
    out = {"n_seq": len(B), "bitwise_equal_counts_of_1080": ck, "all_bitwise_pass": all(v == 1080 for v in ck.values()),
           "global_keep_frac": keep, "global_keep_strictly_decreasing": bool(all(np.diff(kv) < 0)),
           "per_seq_keep_nonincreasing_count": int(per_seq_mono),
           "n_seq_with_empty_variant": {k: sum(k in b["empty_center"] for b in B.values()) for k in keep},
           "variant_keys_att": [akey(a) for a in ATT], "variant_keys_ext": [ekey(k, v) for k, v in EXT]}
    json.dump({"summary": out, "per_seq": B}, open(f"{OUT_DIR}/results/e10a_checks.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
