import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import base64
import json
import os
import sys
from multiprocessing import Pool

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch

G = os.path.join(os.environ.get("OUT_DIR", "out"), "rgb_wifi_gated")
N = os.path.join(os.environ.get("OUT_DIR", "out"), "scaleup_crossenv")
import step3_gated_fusion as s3
s3.OUT_DIR = s3.CACHE = "/nonexistent_guard"
import step4_personal_multirf as s4
import step6_wifi_signal_processing as s6
import step7_per_rep_coaching as s7
import step9_scaleup_crossenv as s9
s3.OUT_DIR = s3.CACHE = "/nonexistent_guard"
s6.OUT = s7.OUT = "/nonexistent_guard"

OUT_DIR = os.path.join(os.environ.get("OUT_DIR", "out"), "demo/export")
MODEL = f"{N}/models/models_s9_cross40_mmw_seed0.pt"
RES = f"{N}/results/results_s9_cross40_mmw.json"
CI = f"{N}/results/results_s9b_ci.json"
ROOT = s3.ROOT
ACTIONS = {"A06": "Mark time", "A09": "Lunge (left front)", "A10": "Lunge (right front)", "A12": "Squat",
           "A15": "Lunge (left side)", "A16": "Lunge (right side)", "A19": "Picking up things", "A26": "Jumping up"}
FRESH = s9.FRESH
RADAR_MAX_PTS = 48
RAND75_SEED = 0

def knee_rom(x, a, b):
    return np.ptp(s4.knee_angles(x)[a:b + 1], 0).mean()

def wifi_gt(seq):
    import scipy.io as sio
    d = f"{ROOT}/{seq.replace('_', '/')}"
    gt = np.load(f"{d}/ground_truth.npy")
    amp = s3.interp_nonfinite(np.concatenate(
        [sio.loadmat(f"{d}/wifi-csi/frame{i:03d}.mat")["CSIamp"] for i in range(1, 298)], -1))
    amp = s3.zscore_t(amp).reshape(3, 114, 297, 10).mean(-1)
    pcs = np.stack([s6.pca_first(amp[a], 1)[0] for a in range(3)])
    wifi_pc = pcs[np.argmax(pcs.std(1))]
    gt_pc = s6.pca_first((gt - gt[:, :1]).reshape(297, -1).T, 1)[0]
    return seq, wifi_pc, s7.peaks_from_signal(wifi_pc, s7.FS_FRAME), s7.peaks_from_signal(gt_pc, s7.FS_FRAME)

def gt_only(seq):
    gt = np.load(f"{ROOT}/{seq.replace('_', '/')}/ground_truth.npy")
    gt_pc = s6.pca_first((gt - gt[:, :1]).reshape(297, -1).T, 1)[0]
    return seq, s7.peaks_from_signal(gt_pc, s7.FS_FRAME)

def radar_points(seq, T):
    rng = np.random.default_rng(0)
    out = []
    for t in range(T):
        f = 3 * t + 1
        p = np.concatenate([np.fromfile(f"{ROOT}/{seq.replace('_', '/')}/mmwave/frame{i:03d}.bin", dtype=np.float64).reshape(-1, 5)
                            for i in range(f, min(f + 3, 298))])
        if len(p) > RADAR_MAX_PTS:
            p = p[rng.choice(len(p), RADAR_MAX_PTS, replace=False)]
        out.append(p)
    return out

def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.set_num_threads(16)
    paths = sorted(f"{N}/cache/{f}" for f in os.listdir(f"{N}/cache") if f.endswith(".npz") and f.startswith("E0"))
    assert len(paths) == 1080
    data = []
    for p in paths:
        z = np.load(p); name = os.path.basename(p)[:-4]
        data.append(dict(seq=name, env=name[:3], subj=name.split("_")[1], kp=z["kp"], gt=z["gt"], rf=[z["mmw"]]))
    tr, val, te = s9.split(data, "cross40")
    w = np.concatenate([d["rf"][0] for d in tr])
    mu, sd_raw = w.mean(0), w.std(0)
    n_floor = int((sd_raw < 1e-3).sum())
    ref = json.load(open(RES))["norm_diag"]["mmw"]["n_sd_floored"]
    assert n_floor == ref == 172, (n_floor, ref)
    sd = np.where(sd_raw < 1e-3, 1.0, sd_raw)
    for d in te:
        d["mmw_n"] = np.clip((d["rf"][0] - mu) / sd, -10, 10).astype(np.float32)

    ck = torch.load(MODEL, map_location="cpu", weights_only=False)
    fus = s4.GatedMultiRF(s3.RGBNet(), [969], 0.3); fus.load_state_dict(ck["fusion"]); fus.eval()
    rgbnet = fus.rgb

    @torch.no_grad()
    def run(kp, h_rf):
        x = torch.tensor(kp[None])
        pose_rgb, h_r = rgbnet(x)
        conf = x.reshape(1, -1, 17, 3)[..., 2].transpose(1, 2)
        h = fus.mix(torch.cat([h_r, h_rf, conf], 1))
        delta = fus.delta(h).transpose(1, 2).reshape(1, -1, 17, 3)
        g = torch.sigmoid(fus.gate(h)).transpose(1, 2)[..., None]
        out = pose_rgb + g * delta
        return pose_rgb[0].numpy(), out[0].numpy(), torch.linalg.norm(g * delta, dim=-1)[0].numpy()

    with torch.no_grad():
        for d in te:
            d["h_rf"] = fus.rf([torch.tensor(d["mmw_n"][None])], torch.ones(1, 1))

    d0 = te[0]
    with torch.no_grad():
        full = fus(torch.tensor(d0["kp"][2][None]), [torch.tensor(d0["mmw_n"][None])], torch.ones(1, 1))[0].numpy()
    assert np.abs(full - run(d0["kp"][2], d0["h_rf"])[1]).max() < 1e-6

    cand = [d for d in te if d["seq"].split("_")[2] in ACTIONS]
    assert len(cand) == 64, len(cand)
    with Pool(32) as pool:
        wg = {r[0]: r for r in pool.map(wifi_gt, [d["seq"] for d in cand])}
    T = 99
    rows = []
    for d in cand:
        _, pc, wpk, gpk = wg[d["seq"]]
        ww = s7.rep_windows(s7.to_steps(wpk, T)); gw = s7.rep_windows(s7.to_steps(gpk, T))
        g = d["gt"]
        r_rgb, r_ours, _ = run(d["kp"][2], d["h_rf"])
        kg, kr, ko = s4.knee_angles(g), s4.knee_angles(r_rgb), s4.knee_angles(r_ours)
        rom = lambda k: np.ptp(k, 0)
        dark_gain = float(np.abs(rom(kr) - rom(kg)).mean() - np.abs(rom(ko) - rom(kg)).mean())
        dark_mpjpe_gain = float(1000 * (np.linalg.norm(r_rgb - g, axis=-1).mean() - np.linalg.norm(r_ours - g, axis=-1).mean()))
        cover = None; cover_gain = float("nan")
        if gw:
            cover = max(gw, key=lambda ab: knee_rom(g, *ab))
            kp = s3.apply_blackout(d["kp"][0], np.isin(np.arange(T), np.arange(cover[0], cover[1] + 1)))
            c_rgb, c_ours, _ = run(kp, d["h_rf"])
            cover_gain = float(abs(knee_rom(c_rgb, *cover) - knee_rom(g, *cover)) - abs(knee_rom(c_ours, *cover) - knee_rom(g, *cover)))
        rows.append(dict(seq=d["seq"], subj=d["subj"], action=d["seq"].split("_")[2], fresh=d["subj"] in FRESH,
                         n_wifi_windows=len(ww), n_gt_windows=len(gw), dark_knee_rom_gain_deg=dark_gain,
                         cover_rep_knee_rom_gain_deg=cover_gain, dark_mpjpe_gain_mm=dark_mpjpe_gain,
                         cover_window=None if cover is None else [int(cover[0]), int(cover[1])],
                         score=dark_gain + cover_gain if np.isfinite(cover_gain) else float("nan")))
    picked = []
    for a in ACTIONS:
        el = [r for r in rows if r["action"] == a and r["n_wifi_windows"] >= 2 and np.isfinite(r["score"])]
        fr = [r for r in el if r["fresh"]]
        pool_ = fr if fr else el
        best = max(pool_, key=lambda r: r["score"])
        best = dict(best, role="ranked", why=f"best score among {'fresh' if fr else 'all test (no fresh eligible)'} "
                    f"eligible {a} clips ({len(pool_)} eligible), score {best['score']:.1f} deg")
        picked.append(best)
    names = {r["seq"] for r in picked}
    rest = [r for r in rows if r["seq"] not in names]
    h1 = min(rest, key=lambda r: r["dark_mpjpe_gain_mm"])
    picked.append(dict(h1, role="hard_radar", why=f"smallest dark MPJPE gain among unpicked candidates ({h1['dark_mpjpe_gain_mm']:.1f} mm)"))
    names.add(h1["seq"])
    nw = [r for r in rows if r["n_wifi_windows"] < 2 and r["seq"] not in names]
    h2 = sorted(nw, key=lambda r: (-r["n_gt_windows"], not r["fresh"], r["seq"]))[0]
    picked.append(dict(h2, role="hard_wifi", why=f"WiFi gives {h2['n_wifi_windows']} windows while GT gives {h2['n_gt_windows']}"))
    json.dump({"rule": __doc__, "candidates": rows, "picked": picked}, open(f"{OUT_DIR}/selection.json", "w"), indent=1)
    print("picked", [(p["seq"], p["role"], round(p["score"], 1) if np.isfinite(p["score"]) else None) for p in picked], flush=True)

    trc = [d for d in tr if d["seq"].split("_")[2] in ACTIONS]
    with Pool(32) as pool:
        gtr = dict(pool.map(gt_only, [d["seq"] for d in trc]))
    typical = {}
    for a in ACTIONS:
        roms = [knee_rom(d["gt"], x, y) for d in trc if d["seq"].split("_")[2] == a
                for x, y in s7.rep_windows(s7.to_steps(gtr[d["seq"]], T))]
        typical[a] = {"median_rep_knee_rom_deg": float(np.median(roms)), "n_reps": len(roms),
                      "n_seq": sum(d["seq"].split("_")[2] == a for d in trc)}

    sdict = {k: v.float().numpy() for k, v in fus.state_dict().items() if not k.startswith("rf.")}
    W = {}
    W["inp_w"] = sdict["rgb.enc.inp.1.weight"].T
    W["inp_b"] = sdict["rgb.enc.inp.1.bias"]
    for i in range(4):
        W[f"c{i}_w"] = sdict[f"rgb.enc.blocks.{i}.0.weight"].transpose(2, 1, 0)
        W[f"c{i}_b"] = sdict[f"rgb.enc.blocks.{i}.0.bias"]
    W["head_w"] = sdict["rgb.head.weight"][:, :, 0].T
    W["head_b"] = sdict["rgb.head.bias"]
    W["mix_w"] = sdict["mix.0.weight"].transpose(2, 1, 0)
    W["mix_b"] = sdict["mix.0.bias"]
    W["delta_w"] = sdict["delta.weight"][:, :, 0].T
    W["delta_b"] = sdict["delta.bias"]
    W["gate_w"] = sdict["gate.weight"][:, :, 0].T
    W["gate_b"] = sdict["gate.bias"]
    manifest = {k: list(v.shape) for k, v in W.items()}
    n_param = int(sum(v.size for v in W.values()))
    weights_b64 = b64(np.concatenate([v.ravel() for v in W.values()]).astype(np.float16))

    clips = []; tests = []
    byname = {d["seq"]: d for d in te}
    for ci, p in enumerate(picked):
        d = byname[p["seq"]]; seq = d["seq"]
        _, pc, wpk, gpk = wg[seq]
        ref = s7.wifi_and_gt_reps(f"{ROOT}/{seq.replace('_', '/')}")
        assert np.array_equal(ref[1] if ref[1] is not None else [], wpk if wpk is not None else [])
        ww = s7.rep_windows(s7.to_steps(wpk, T)); gw = s7.rep_windows(s7.to_steps(gpk, T))
        presets = {}
        masks = {"clean": (0, None), "occluded": (1, None), "dark": (2, None)}
        if p["cover_window"]:
            a, b = p["cover_window"]; masks["cover_rep"] = (0, np.isin(np.arange(T), np.arange(a, b + 1)))
        masks["random75"] = (0, s3.blackout_mask(T, 0.75, np.random.default_rng(RAND75_SEED)))
        for nm, (c, m) in masks.items():
            kp = d["kp"][c] if m is None else s3.apply_blackout(d["kp"][c], m)
            pr, po, corr = run(kp, d["h_rf"])
            presets[nm] = {"cond": c, "mask": [] if m is None else np.flatnonzero(m).tolist(),
                           "rgb": b64(pr.astype(np.float16)), "ours": b64(po.astype(np.float16)),
                           "corr_mm": b64((1000 * corr).astype(np.float16))}
        pts = radar_points(seq, T)
        cnt = np.array([len(x) for x in pts], np.int32)
        allp = np.concatenate(pts) if cnt.sum() else np.zeros((0, 5))
        q = np.clip(np.round(np.c_[allp[:, 1] * 50, allp[:, 2] * 50, (allp[:, 0] - 3.0) * 50, allp[:, 4] * 100]), -127, 127).astype(np.int8)
        clips.append({
            "seq": seq, "subj": d["subj"], "env": d["env"], "action": p["action"], "action_name": ACTIONS[p["action"]],
            "role": p["role"], "why": p["why"], "fresh": p["fresh"],
            "kp": [b64(d["kp"][c].astype(np.float16)) for c in range(3)],
            "gt": b64(np.round(d["gt"] * 10000).astype(np.int16)),
            "h_rf": b64(d["h_rf"][0].numpy().T.astype(np.float16)),
            "radar_cnt": cnt.tolist(), "radar": b64(q),
            "wifi_pc": b64((pc / (np.abs(pc).max() + 1e-9)).astype(np.float16)),
            "wifi_windows": [list(map(int, x)) for x in ww], "gt_windows": [list(map(int, x)) for x in gw],
            "presets": presets, "typical_rom_deg": typical[p["action"]]["median_rep_knee_rom_deg"]})

        rng = np.random.default_rng(1000 + ci)
        for k in range(2):
            c = int(rng.integers(0, 3)); m = s3.blackout_mask(T, float(rng.uniform(0.1, 0.8)), rng)
            pr, po, corr = run(s3.apply_blackout(d["kp"][c], m), d["h_rf"])
            tests.append({"clip": ci, "cond": c, "mask": np.flatnonzero(m).tolist(),
                          "ours": b64(po.astype(np.float32)), "rgb": b64(pr.astype(np.float32))})

    res = json.load(open(RES)); ci_ = json.load(open(CI))
    R = res["results_mean_std"]
    about = {"src_results": RES, "src_ci": CI,
             "seed_mean_std_mpjpe": {f"{c}|{m}": R[f"{c} | {m}"]["mpjpe"] for c in ["clean", "occluded", "dark", "blackout75"] for m in ["RGB", "RGB+RF"]},
             "seed_mean_std_knee_rom": {f"{c}|{m}": R[f"{c} | {m}"]["knee_rom"] for c in ["clean", "dark", "blackout75"] for m in ["RGB", "RGB+RF"]},
             "rf_only_mpjpe": R["- | RF only"]["mpjpe"],
             "ci_ensemble": {c: {k: ci_["s9_cross40_mmw"][c]["all"][k] for k in ["RGB", "RGB+mmW", "diff_mean", "ci95_subj", "n_subj_improved"]}
                             for c in ["clean", "dark", "blackout75"]},
             "n_train_seq": res["split"]["n_seq"]["train"], "n_test_seq": res["split"]["n_seq"]["test"]}
    out = {"meta": {"model": MODEL, "n_param_live": n_param, "radar_quant": "lateral*50, vertical*50, (depth-3)*50, doppler*100, int8",
                    "gt_quant": "int16, 0.1 mm", "T": T, "step_hz": 10 / 3, "rand75_seed": RAND75_SEED,
                    "typical_depth": typical},
           "manifest": manifest, "weights": weights_b64, "clips": clips, "tests": tests, "about": about}
    json.dump(out, open(f"{OUT_DIR}/demo_data.json", "w"))
    print("params", n_param, "size MB", os.path.getsize(f"{OUT_DIR}/demo_data.json") / 1e6, "typical", typical)

if __name__ == "__main__":
    main()
