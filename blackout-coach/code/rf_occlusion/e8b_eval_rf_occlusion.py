import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import argparse, json, os, sys, time
sys.dont_write_bytecode = True
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
import numpy as np
import torch
import step13_extra_eval as h
s9, s3, s4 = h.s9, h.s3, h.s4
s3.OUT_DIR = s3.CACHE = "/nonexistent_guard"
h.OUT_DIR = "/nonexistent_guard"

OUT_DIR = os.path.join(os.environ.get("OUT_DIR", "out"), "e8_rf_occlusion")
VCACHE = f"{OUT_DIR}/cache"
VARIANTS = ["lower_del", "upper_del", "empty", "drop25", "drop50", "drop75", "drop90", "clutter", "drop50_clutter"]
dev = h.dev

def rf_conditions():

    C = {"clean": (0, 0.0, 0, None, 0.0, 0)}
    for f in (0.25, 0.5, 0.75, 1.0):
        C[f"rf_blackout{int(100 * f)}"] = (0, 0.0, 0, "empty", f, 0)
    for v in ("lower_del", "upper_del"):
        for f in (0.25, 0.5, 0.75, 1.0):
            C[f"rf_{v}{int(100 * f)}"] = (0, 0.0, 0, v, f, 0)
    for v in ("drop25", "drop50", "drop75", "drop90", "clutter", "drop50_clutter"):
        C[f"rf_{v}"] = (0, 0.0, 0, v, 1.0, 0)

    for c, (ci, fr) in {**s3.conditions(), "blackout100": (0, 1.0)}.items():
        if c != "clean":
            C[f"CAM-{c}"] = (ci, fr, 0, None, 0.0, 0)

    for v, f in [("empty", 1.0), ("empty", 0.5), ("lower_del", 1.0), ("drop75", 1.0)]:
        C[f"CAM-dark+rf_{v}{int(100 * f)}"] = (2, 0.0, 0, v, f, 0)
    for f in (0.25, 0.5, 0.75):
        C[f"CAM-blackout{int(100 * f)}+rf_blackout{int(100 * f)}_same"] = (0, f, 0, "empty", f, 0)
        C[f"CAM-blackout{int(100 * f)}+rf_blackout{int(100 * f)}_indep"] = (0, f, 0, "empty", f, 1)
    return C

def masks(N, T, frac, seed):
    if seed == 0:
        return h.make_masks(N, T, frac)
    if frac >= 1:
        return np.ones((N, T), bool)
    rng = np.random.default_rng(seed)
    return np.stack([s3.blackout_mask(T, frac, rng) for _ in range(N)])

def load_aug_models(P, tag):
    M = h.load_models(P)
    out = []
    for seed, (rgb, _, rfo) in zip((0, 1, 2), M):
        ck = torch.load(f"{OUT_DIR}/models/models_{tag}_{P}_seed{seed}.pt", map_location=dev, weights_only=False)
        fus = s4.GatedMultiRF(s3.RGBNet().to(dev), [969], 0.3).to(dev); fus.load_state_dict(ck["fusion"]); fus.eval()
        out.append((rgb, fus, rfo))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["orig", "aug"], required=True)
    ap.add_argument("--tag", default="e8aug")
    args = ap.parse_args()
    t0 = time.time()
    raw = h.load_raw()
    protos = h.PROTOS if args.set == "orig" else ["cross40"]
    C = rf_conditions()
    report = {"meta": {"set": args.set, "conditions": {k: list(v) for k, v in C.items()},
                       "condition_tuple": "camera kp idx, camera frac, camera mask seed, rf variant, rf frac, rf mask seed",
                       "gpu": torch.cuda.get_device_name(0), "ensemble": "mean pose of seeds 0,1,2"}}
    for P in protos:
        tr, val, te = s9.split(raw, P)
        w = np.concatenate([d["mmw"] for d in tr]); mu, sd = w.mean(0), w.std(0); sd = np.where(sd < 1e-3, 1.0, sd)
        nz = lambda a: np.clip((a - mu) / sd, -10, 10).astype(np.float32)
        Rt = np.stack([nz(d["mmw"]) for d in te])
        V = {v: [] for v in VARIANTS}
        for d in te:
            z = np.load(f"{VCACHE}/{d['seq']}.npz")
            assert np.array_equal(z["clean"], d["mmw"])
            for v in VARIANTS:
                V[v].append(nz(z[v]))
        V = {v: np.stack(a) for v, a in V.items()}
        M = h.load_models(P) if args.set == "orig" else load_aug_models(P, args.tag)
        KPt = np.stack([d["kp"] for d in te]); Gt = np.stack([d["gt"] for d in te]).astype(np.float64)
        Nt, T = KPt.shape[0], KPt.shape[2]
        subj = np.array([d["subj"] for d in te])
        R = {"n_test": Nt}
        store = {"subj": subj, "seq": np.array([d["seq"] for d in te])}
        if args.set == "orig":
            z = np.load(f"{h.N9}/results/preds_s9_{P}_mmw.npz")
            f = h.forward(M, KPt[:, 0], Rt)
            rep = {"RGB|clean": float(np.abs(f["rgb"] - z["RGB|clean"]).max()),
                   "RGB+RF|clean": float(np.abs(f["ours"] - z["RGB+RF|clean"]).max()),
                   "RF only|-": float(np.abs(f["rf"] - z["RF only|-"]).max())}
            assert max(rep.values()) < 1e-3, rep
            R["repro_max_abs_diff_m"] = rep
        res = {}
        for c, (ci, cfr, cseed, v, rfr, rseed) in C.items():
            cm = masks(Nt, T, cfr, cseed) if cfr > 0 else np.zeros((Nt, T), bool)
            X = h.cond_input(KPt, ci, cm)
            rm = masks(Nt, T, rfr, rseed) if v else np.zeros((Nt, T), bool)
            Rc = np.where(rm[..., None], V[v], Rt) if v else Rt
            f = h.forward(M, X, Rc)
            r = {}
            for k in ("rgb", "ours", "rf"):
                e = 1000 * np.linalg.norm(f[k] - Gt, axis=-1)
                store[f"mpjpe|{c}|{k}"] = e.mean((1, 2)).astype(np.float32)
                store[f"lower|{c}|{k}"] = e[..., s3.LOWER].mean((1, 2)).astype(np.float32)
                r[k] = {"mpjpe": float(e.mean()), "lower": float(e[..., s3.LOWER].mean())}
            cmag = 1000 * np.linalg.norm(f["corr"], axis=-1).mean(-1); g = f["gate"].mean(-1)
            r["corr_mm_all"] = float(cmag.mean()); r["gate_all"] = float(g.mean())
            if rm.any() and (~rm).any():
                r.update({"corr_mm_rf_blocked": float(cmag[rm].mean()), "corr_mm_rf_visible": float(cmag[~rm].mean()),
                          "gate_rf_blocked": float(g[rm].mean()), "gate_rf_visible": float(g[~rm].mean())})
            if cm.any() and (~cm).any():
                r.update({"corr_mm_cam_blocked": float(cmag[cm].mean()), "corr_mm_cam_visible": float(cmag[~cm].mean())})
            r["actual_rf_blocked_frac"] = float(rm.mean()); r["actual_cam_blocked_frac"] = float(cm.mean())
            r["ours_minus_rgb_mpjpe"] = r["ours"]["mpjpe"] - r["rgb"]["mpjpe"]
            store[f"corrmag|{c}"] = cmag.mean(-1).astype(np.float32)
            res[c] = r
        R["results"] = res
        R["no_harm_violations_ours_gt_rgb"] = {c: r["ours_minus_rgb_mpjpe"] for c, r in res.items() if r["ours_minus_rgb_mpjpe"] > 0}
        report[P] = R
        np.savez_compressed(f"{OUT_DIR}/results/e8b_{args.set}_{P}.npz", **store)
        print(P, f"{time.time() - t0:.0f}s", "violations", R["no_harm_violations_ours_gt_rgb"], flush=True)
        for c in ["clean", "rf_blackout100", "rf_lower_del100", "rf_drop90", "CAM-dark", "CAM-dark+rf_empty100"]:
            r = res[c]; print(f"  {c:28s} RGB {r['rgb']['mpjpe']:.1f} RF {r['rf']['mpjpe']:.1f} ours {r['ours']['mpjpe']:.1f}", flush=True)
    json.dump(report, open(f"{OUT_DIR}/results/e8b_{args.set}.json", "w"), indent=1)

if __name__ == "__main__":
    main()
