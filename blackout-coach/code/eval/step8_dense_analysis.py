import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import glob
import json

import numpy as np
import torch
from scipy.stats import spearmanr

import step3_gated_fusion as s3
import step4_personal_multirf as s4

OUT = s3.OUT_DIR
DT = 0.3
G = 9.81
DAILY = [2, 3, 4, 5, 13, 14, 17, 18, 19, 20, 21, 22, 23, 27]
REHAB = [1, 6, 7, 8, 9, 10, 11, 12, 15, 16, 24, 25, 26]
JOINTS = ["pelvis", "hipA", "kneeA", "ankleA", "hipB", "kneeB", "ankleB", "spine", "thorax", "neck",
          "head", "shoulderA", "elbowA", "wristA", "shoulderB", "elbowB", "wristB"]

SEGMENTS = [(0.0694, 10, 8, 0.5002), (0.4346, 8, 0, 0.5138),
            (0.0271, 11, 12, 0.5772), (0.0162, 12, 13, 0.4574), (0.0061, 13, 13, 0.0),
            (0.0271, 14, 15, 0.5772), (0.0162, 15, 16, 0.4574), (0.0061, 16, 16, 0.0),
            (0.1416, 1, 2, 0.4095), (0.0433, 2, 3, 0.4395), (0.0137, 3, 3, 0.0),
            (0.1416, 4, 5, 0.4095), (0.0433, 5, 6, 0.4395), (0.0137, 6, 6, 0.0)]

def com(x):
    c = sum(m * (x[:, p] + f * (x[:, d] - x[:, p])) for m, p, d, f in SEGMENTS)
    return c / sum(s[0] for s in SEGMENTS)

def physics(pred_g, gt_g):
    a_p = np.diff(com(pred_g), 2, 0) / DT ** 2
    a_g = np.diff(com(gt_g), 2, 0) / DT ** 2
    f_err = np.linalg.norm(a_p - a_g, axis=-1).mean() / G
    up_force = lambda a: G - a[:, 1]
    return f_err, float((up_force(a_p) < 0).mean()), float((up_force(a_g) < 0).mean())

def boot_ci(d, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

def main():
    dev = "cuda"
    paths = sorted(glob.glob(f"{s3.CACHE}/E0[12]_*.npz"))
    data = []
    for p in paths:
        z = np.load(p); name = p.split("/")[-1][:-4]
        data.append(dict(seq=name, subj=name.split("_")[1], act=int(name.split("_")[2][1:]),
                         kp=z["kp"], gt=z["gt"], rf=[z["mmw"]]))
    report = {}
    for proto in ["cross", "personal"]:
        tr, val, te = s4.split(data, type("A", (), {"protocol": proto})())
        w = np.concatenate([d["rf"][0] for d in tr]); mu, sd = w.mean(0), w.std(0); sd = np.where(sd < 1e-3, 1.0, sd)
        models = []
        for seed in (0, 1, 2):
            ck = torch.load(f"{OUT}/models_s4_final_{proto}_mmw_seed{seed}.pt", map_location=dev, weights_only=False)
            rgb = s3.RGBNet().to(dev); rgb.load_state_dict(ck["rgb"]); rgb.eval()
            fus = s4.GatedMultiRF(s3.RGBNet().to(dev), [969], 0.3).to(dev); fus.load_state_dict(ck["fusion"]); fus.eval()
            models.append((rgb, fus))
        roots = {}
        for d in te:
            raw = np.load(f"{s3.ROOT}/{d['seq'].replace('_', '/')}/ground_truth.npy")[0::3]
            roots[d["seq"]] = raw[:, :1]
            assert np.allclose(raw - raw[:, :1], d["gt"], atol=1e-5)
        y_down = np.mean([np.mean(d["gt"][:, [3, 6], 1] - d["gt"][:, [1, 4], 1]) for d in te]) > 0

        def predict(ci, frac):
            out = {}
            rng = np.random.default_rng(123)
            for d in te:
                x = d["kp"][ci]
                if frac > 0:
                    x = s3.apply_blackout(x, s3.blackout_mask(len(x), frac, rng)) if frac < 1 else np.zeros_like(x)
                xt = torch.tensor(x[None], device=dev)
                rt = [torch.tensor(np.clip((d["rf"][0] - mu) / sd, -10, 10)[None].astype(np.float32), device=dev)]
                with torch.no_grad():
                    pr = np.mean([m[0](xt)[0][0].cpu().numpy() for m in models], 0)
                    pf = np.mean([m[1](xt, rt, torch.ones(1, 1, device=dev))[0].cpu().numpy() for m in models], 0)
                out[d["seq"]] = (pr, pf)
            return out

        def seq_metrics(pred, d):
            gt = d["gt"]
            err = np.linalg.norm(pred - gt, axis=-1)
            acc = np.linalg.norm(np.diff(pred, 2, 0) - np.diff(gt, 2, 0), axis=-1).mean()
            ka, kg = s4.knee_angles(pred), s4.knee_angles(gt)
            f_err, nonphys, nonphys_gt = physics(pred + roots[d["seq"]], gt + roots[d["seq"]])
            return dict(mpjpe=1000 * err.mean(), joint=1000 * err.mean(0), accel=1000 * acc,
                        knee_rom=np.abs(np.ptp(ka, 0) - np.ptp(kg, 0)).mean(), force_err_bw=f_err,
                        nonphys=nonphys, nonphys_gt=nonphys_gt)

        res = {"n_test_sequences": len(te), "camera_y_points_down": bool(y_down), "curve": {}}
        for frac in [round(0.1 * i, 1) for i in range(11)]:
            P = predict(0, frac)
            M = {k: [seq_metrics(P[d["seq"]][k], d) for d in te] for k in (0, 1)}
            res["curve"][str(frac)] = {name: {m: float(np.mean([x[m] for x in M[k]])) for m in ["mpjpe", "knee_rom", "accel", "force_err_bw", "nonphys"]}
                                       for k, name in [(0, "RGB"), (1, "RGB+mmWave")]}
            print(proto, "blackout", frac, {n: {m: round(v, 3) for m, v in r.items()} for n, r in res["curve"][str(frac)].items()}, flush=True)
        for cname, (ci, frac) in {"clean": (0, 0.0), "dark": (2, 0.0), "blackout75": (0, 0.75)}.items():
            P = predict(ci, frac)
            M = {k: [seq_metrics(P[d["seq"]][k], d) for d in te] for k in (0, 1)}
            block = {}
            for m in ["mpjpe", "knee_rom", "accel", "force_err_bw"]:
                a = np.array([x[m] for x in M[0]]); b = np.array([x[m] for x in M[1]])
                diff = b - a
                block[m] = {"RGB": float(a.mean()), "RGB+mmWave": float(b.mean()), "diff_mean": float(diff.mean()),
                            "diff_ci95": boot_ci(diff), "frac_seq_improved": float((diff < 0).mean())}
            block["per_joint_mm"] = {"RGB": dict(zip(JOINTS, np.mean([x["joint"] for x in M[0]], 0).round(1).tolist())),
                                     "RGB+mmWave": dict(zip(JOINTS, np.mean([x["joint"] for x in M[1]], 0).round(1).tolist()))}
            groups = {"rehab": REHAB, "daily": DAILY}
            block["per_group_mpjpe"] = {g: {n: float(np.mean([x["mpjpe"] for x, d in zip(M[k], te) if d["act"] in acts]))
                                            for k, n in [(0, "RGB"), (1, "RGB+mmWave")]} for g, acts in groups.items()}
            block["per_action_mpjpe"] = {f"A{a:02d}": {n: float(np.mean([x["mpjpe"] for x, d in zip(M[k], te) if d["act"] == a]))
                                                       for k, n in [(0, "RGB"), (1, "RGB+mmWave")]}
                                         for a in sorted({d["act"] for d in te})}
            block["per_subject_mpjpe"] = {s: {n: float(np.mean([x["mpjpe"] for x, d in zip(M[k], te) if d["subj"] == s]))
                                              for k, n in [(0, "RGB"), (1, "RGB+mmWave")]} for s in sorted({d["subj"] for d in te})}
            fe = np.array([x["force_err_bw"] for x in M[0] + M[1]]); ae = np.array([x["accel"] for x in M[0] + M[1]])
            mp = np.array([x["mpjpe"] for x in M[0] + M[1]])
            block["physics"] = {"spearman_force_vs_accel": float(spearmanr(fe, ae)[0]),
                                "spearman_force_vs_mpjpe": float(spearmanr(fe, mp)[0]),
                                "nonphys_frac": {"GT": float(np.mean([x["nonphys_gt"] for x in M[0]])),
                                                 "RGB": float(np.mean([x["nonphys"] for x in M[0]])),
                                                 "RGB+mmWave": float(np.mean([x["nonphys"] for x in M[1]]))}}
            res[cname] = block
            print(proto, cname, json.dumps({m: block[m] for m in ["mpjpe", "knee_rom", "accel", "force_err_bw", "physics", "per_group_mpjpe", "per_subject_mpjpe"]}), flush=True)
        report[proto] = res
    json.dump(report, open(f"{OUT}/results_s8_dense_analysis.json", "w"), indent=1, default=float)

if __name__ == "__main__":
    main()
