import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import glob
import json
from multiprocessing import Pool

import numpy as np
import scipy.io as sio
import torch
from scipy.signal import find_peaks

import step3_gated_fusion as s3
import step4_personal_multirf as s4
import step6_wifi_signal_processing as s6

OUT = s3.OUT_DIR
CONDS = {"clean": (0, 0.0), "dark": (2, 0.0), "blackout50": (0, 0.5), "blackout75": (0, 0.75)}
FS_FRAME, STRIDE = 10.0, 3

def peaks_from_signal(sig, fs):
    period, _ = s6.first_peak_period(sig, fs)
    if not np.isfinite(period):
        return None
    pk, _ = find_peaks(sig - sig.mean(), distance=max(1, int(0.7 * period * fs)))
    return pk

def wifi_and_gt_reps(seq_dir):
    gt = np.load(f"{seq_dir}/ground_truth.npy")
    amp = s3.interp_nonfinite(np.concatenate(
        [sio.loadmat(f"{seq_dir}/wifi-csi/frame{i:03d}.mat")["CSIamp"] for i in range(1, 298)], -1))
    amp = s3.zscore_t(amp).reshape(3, 114, 297, 10).mean(-1)
    pcs = np.stack([s6.pca_first(amp[a], 1)[0] for a in range(3)])
    wifi_pc = pcs[np.argmax(pcs.std(1))]
    gt_pc = s6.pca_first((gt - gt[:, :1]).reshape(297, -1).T, 1)[0]
    _, gt_ac = s6.first_peak_period(gt_pc, FS_FRAME)
    return seq_dir, peaks_from_signal(wifi_pc, FS_FRAME), peaks_from_signal(gt_pc, FS_FRAME), gt_ac

def to_steps(pk, T):
    return None if pk is None else np.unique(np.clip(pk // STRIDE, 0, T - 1))

def rep_windows(bounds, min_len=3):
    if bounds is None or len(bounds) < 2:
        return []
    return [(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b - a >= min_len]

def rep_metrics(pred, gt, windows):
    ka, kg = s4.knee_angles(pred), s4.knee_angles(gt)
    rom_err, asym_err = [], []
    for a, b in windows:
        rp, rg = np.ptp(ka[a:b + 1], 0), np.ptp(kg[a:b + 1], 0)
        rom_err.append(np.abs(rp - rg).mean())
        asym_err.append(abs((rp[0] - rp[1]) - (rg[0] - rg[1])))
    return rom_err, asym_err

def load_models(proto, seed, dims, dev):
    ck = torch.load(f"{OUT}/models_s4_final_{proto}_mmw_seed{seed}.pt", map_location=dev, weights_only=False)
    rgb = s3.RGBNet().to(dev); rgb.load_state_dict(ck["rgb"]); rgb.eval()
    fus = s4.GatedMultiRF(s3.RGBNet().to(dev), dims, 0.3).to(dev); fus.load_state_dict(ck["fusion"]); fus.eval()
    return rgb, fus

def main():
    dev = "cuda"
    paths = sorted(glob.glob(f"{s3.CACHE}/E0[12]_*.npz"))
    data = []
    for p in paths:
        z = np.load(p); name = p.split("/")[-1][:-4]
        data.append(dict(seq=name, subj=name.split("_")[1], kp=z["kp"], gt=z["gt"], rf=[z["mmw"]]))
    seq_dirs = {d["seq"]: f"{s3.ROOT}/{d['seq'].replace('_', '/')}" for d in data}
    out = {}
    for proto in ["personal", "cross"]:
        args = type("A", (), {"protocol": proto})()
        tr, val, te = s4.split(data, args)
        w = np.concatenate([d["rf"][0] for d in tr]); mu, sd = w.mean(0), w.std(0); sd = np.where(sd < 1e-3, 1.0, sd)
        rfn = {d["seq"]: np.clip((d["rf"][0] - mu) / sd, -10, 10).astype(np.float32) for d in te}
        with Pool(16) as pool:
            segs = {s.split("/")[-3] + "_" + s.split("/")[-2] + "_" + s.split("/")[-1]: (wpk, gpk, ac)
                    for s, wpk, gpk, ac in pool.map(wifi_and_gt_reps, [seq_dirs[d["seq"]] for d in te])}
        periodic = [d for d in te if segs[d["seq"]][1] is not None and segs[d["seq"]][2] > s6.AC_MIN]
        res = {"n_test_sequences": len(te), "n_periodic": len(periodic)}
        for cname, (ci, frac) in CONDS.items():
            agg = {k: [] for k in ["rom RGB | WiFi seg", "rom RGB+mmWave | WiFi seg", "rom RGB | GT seg",
                                   "rom RGB+mmWave | GT seg", "asym RGB | WiFi seg", "asym RGB+mmWave | WiFi seg",
                                   "count err WiFi", "count err RGB-pose", "count err RGB+mmWave-pose",
                                   "WiFi seg found"]}
            for seed in (0, 1, 2):
                rgb, fus = load_models(proto, seed, [969], dev)
                rng = np.random.default_rng(seed)
                for d in periodic:
                    x = d["kp"][ci]
                    if frac > 0:
                        x = s3.apply_blackout(x, s3.blackout_mask(len(x), frac, rng))
                    xt = torch.tensor(x[None], device=dev)
                    rt = [torch.tensor(rfn[d["seq"]][None], device=dev)]
                    with torch.no_grad():
                        p_rgb = rgb(xt)[0][0].cpu().numpy()
                        p_fus = fus(xt, rt, torch.ones(1, 1, device=dev))[0].cpu().numpy()
                    T = len(d["gt"])
                    wpk, gpk, _ = segs[d["seq"]]
                    w_win = rep_windows(to_steps(wpk, T)); g_win = rep_windows(to_steps(gpk, T))
                    n_gt = len(g_win)
                    agg["WiFi seg found"].append(float(len(w_win) > 0))
                    agg["count err WiFi"].append(abs(len(w_win) - n_gt))
                    for key, p in [("RGB-pose", p_rgb), ("RGB+mmWave-pose", p_fus)]:
                        ppk = peaks_from_signal(s6.pca_first(p.reshape(T, -1).T, 1)[0], FS_FRAME / STRIDE)
                        agg[f"count err {key}"].append(abs(len(rep_windows(ppk)) - n_gt))
                    for key, p in [("RGB", p_rgb), ("RGB+mmWave", p_fus)]:
                        r, a = rep_metrics(p, d["gt"], w_win); agg[f"rom {key} | WiFi seg"] += r; agg[f"asym {key} | WiFi seg"] += a
                        r, _ = rep_metrics(p, d["gt"], g_win); agg[f"rom {key} | GT seg"] += r
            found = np.array(agg["WiFi seg found"], bool)
            res[cname] = {k: (float(np.mean(v)) if len(v) else None) for k, v in agg.items()}
            for k in ["count err WiFi", "count err RGB-pose", "count err RGB+mmWave-pose"]:
                v = np.array(agg[k], float)
                res[cname][k + " (median)"] = float(np.median(v))
                res[cname][k + " (WiFi-found subset, mean)"] = float(v[found].mean())
            res[cname]["n_reps_wifi_seg"] = len(agg["rom RGB | WiFi seg"]) // 3
            print(proto, cname, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in res[cname].items()}, flush=True)
        out[proto] = res
    json.dump(out, open(f"{OUT}/results_s7_per_rep_coaching.json", "w"), indent=1, default=float)

if __name__ == "__main__":
    main()
