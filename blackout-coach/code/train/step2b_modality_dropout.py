import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import glob
import json
import os
from multiprocessing import Pool

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn

ROOT = os.environ.get("MMFI_ROOT", "data/MMFi")
OUT_DIR = os.path.join(os.environ.get("OUT_DIR", "out"), "rgb_wifi_compare")
KP_DIR = f"{OUT_DIR}/kp2d"
TRAIN_SUBJ = [f"S{i:02d}" for i in range(1, 9)]
CONDS = ["clean", "occ", "dark"]
LOWER = [1, 2, 3, 4, 5, 6]
SEEDS = [0, 1, 2]
EPOCHS, LR, HID = 300, 1e-3, 256

def interp_nonfinite(a):
    t = np.arange(a.shape[-1])
    for row in a:
        bad = ~np.isfinite(row)
        if bad.any():
            row[bad] = np.interp(t[bad], t[~bad], row[~bad])
    return a

def load_seq(kp_path):
    seq = os.path.basename(kp_path)[:-4].replace("_", "/")
    d = np.load(kp_path)
    frames = d["frames"]
    kp = d["kp"].copy()
    kp[..., 0] = kp[..., 0] / 640.0 - 0.5
    kp[..., 1] = kp[..., 1] / 480.0 - 0.5
    gt = np.load(f"{ROOT}/{seq}/ground_truth.npy")[frames - 1]
    gt = gt - gt[:, :1]
    amp = np.concatenate([sio.loadmat(f"{ROOT}/{seq}/wifi-csi/frame{i:03d}.mat")["CSIamp"]
                          for i in range(1, 298)], -1).reshape(342, -1)
    amp = interp_nonfinite(amp)
    amp = amp - amp.mean(-1, keepdims=True)
    stride = frames[1] - frames[0]
    win = [amp[:, (f - 1) * 10:(f - 1 + stride) * 10] for f in frames]
    wifi = np.stack([np.concatenate([w.mean(-1), w.std(-1)]) for w in win])
    return dict(seq=seq, kp=kp.reshape(3, len(frames), -1).astype(np.float32),
                wifi=wifi.astype(np.float32), gt=gt.astype(np.float32))

class TCN(nn.Module):
    def __init__(self, d_rgb=51, d_wifi=684, hid=HID, n_layers=4):
        super().__init__()
        self.rgb = nn.Linear(d_rgb, hid // 2)
        self.wifi = nn.Linear(d_wifi, hid // 2)
        self.blocks = nn.ModuleList([nn.Sequential(nn.Conv1d(hid, hid, 5, padding=2 * 2 ** i, dilation=2 ** i),
                                                   nn.GELU()) for i in range(n_layers)])
        self.out = nn.Conv1d(hid, 51, 1)

    def forward(self, rgb, wifi, use_rgb, use_wifi):
        h = torch.cat([self.rgb(rgb) * use_rgb, self.wifi(wifi) * use_wifi], -1).transpose(1, 2)
        for b in self.blocks:
            h = h + b(h)
        return self.out(h).transpose(1, 2).reshape(rgb.shape[0], rgb.shape[1], 17, 3)

def pa_mpjpe(p, g):

    mp, mg = p.mean(1, keepdims=True), g.mean(1, keepdims=True)
    p0, g0 = p - mp, g - mg
    u, s, vt = np.linalg.svd(np.einsum("nji,njk->nik", p0, g0))
    d = np.sign(np.linalg.det(np.einsum("nij,njk->nik", vt.transpose(0, 2, 1), u.transpose(0, 2, 1))))
    s[:, -1] *= d; vt[:, -1] *= d[:, None]
    r = np.einsum("nij,njk->nik", vt.transpose(0, 2, 1), u.transpose(0, 2, 1))
    scale = s.sum(1) / (p0 ** 2).sum((1, 2))
    pa = scale[:, None, None] * np.einsum("nij,nkj->nki", r, p0) + mg
    return np.linalg.norm(pa - g, axis=-1).mean(1)

def metrics(pred, gt):
    P, G = np.concatenate(pred), np.concatenate(gt)
    err = np.linalg.norm(P - G, axis=-1)
    acc = [np.linalg.norm(np.diff(p, 2, 0) - np.diff(g, 2, 0), axis=-1).mean() for p, g in zip(pred, gt)]
    return {"MPJPE": 1000 * err.mean(), "PA-MPJPE": 1000 * pa_mpjpe(P, G).mean(),
            "lower-body MPJPE": 1000 * err[:, LOWER].mean(), "accel err": 1000 * float(np.mean(acc))}

def train(variant, train_data, norm, seed, dev):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    use_rgb, use_wifi = float(variant != "wifi"), float(variant != "rgb")
    p_drop = 0.5 if variant == "fusion_md" else 0.0
    m = TCN().to(dev); opt = torch.optim.AdamW(m.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    kp = torch.tensor(np.stack([d["kp"] for d in train_data]), device=dev)
    wf = torch.tensor(np.stack([(d["wifi"] - norm[0]) / norm[1] for d in train_data]), device=dev)
    gt = torch.tensor(np.stack([d["gt"] for d in train_data]), device=dev)
    n = len(train_data)
    for ep in range(EPOCHS):
        for idx in np.array_split(rng.permutation(n), max(1, n // 16)):
            cond = torch.tensor(rng.integers(0, 3, len(idx)), device=dev)
            rgb = kp[idx, cond]
            uw = use_wifi * (torch.rand(len(idx), 1, 1, device=dev) >= p_drop).float()
            loss = (m(rgb, wf[idx], use_rgb, uw) - gt[idx]).norm(dim=-1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    return m

@torch.no_grad()
def evaluate(m, variant, test_data, norm, cond, dev):
    use_rgb, use_wifi = float(variant != "wifi"), float(variant != "rgb")
    pred = []
    for d in test_data:
        rgb = torch.tensor(d["kp"][cond][None], device=dev)
        wf = torch.tensor(((d["wifi"] - norm[0]) / norm[1])[None], device=dev)
        pred.append(m(rgb, wf, use_rgb, use_wifi)[0].cpu().numpy())
    return metrics(pred, [d["gt"] for d in test_data])

def main():
    paths = sorted(glob.glob(f"{KP_DIR}/E01_*.npz"))
    with Pool(16) as pool:
        data = pool.map(load_seq, paths)
    tr = [d for d in data if d["seq"].split("/")[1] in TRAIN_SUBJ]
    te = [d for d in data if d["seq"].split("/")[1] not in TRAIN_SUBJ]
    w = np.concatenate([d["wifi"] for d in tr])
    norm = (w.mean(0), w.std(0) + 1e-6)
    print(f"train seqs {len(tr)}, test seqs {len(te)}", flush=True)
    dev = "cuda"
    rows = {}
    plan = [("RGB", "rgb", 0), ("RGB + WiFi", "fusion", 0), ("RGB + WiFi (mod. dropout)", "fusion_md", 0),
            ("Occluded RGB", "rgb", 1), ("Occluded RGB + WiFi", "fusion", 1), ("Occluded RGB + WiFi (mod. dropout)", "fusion_md", 1),
            ("Dark RGB", "rgb", 2), ("Dark RGB + WiFi", "fusion", 2), ("Dark RGB + WiFi (mod. dropout)", "fusion_md", 2),
            ("WiFi only", "wifi", 0)]
    mean_pose = np.concatenate([d["gt"] for d in tr]).mean(0)
    rows["Mean pose (no input)"] = [metrics([np.repeat(mean_pose[None], len(d["gt"]), 0) for d in te], [d["gt"] for d in te])]
    for seed in SEEDS:
        models = {v: train(v, tr, norm, seed, dev) for v in ["rgb", "fusion", "fusion_md", "wifi"]}
        for v in ["rgb", "fusion", "wifi"]:
            rows.setdefault(f"[train set] {v}, clean", []).append(evaluate(models[v], v, tr, norm, 0, dev))
        for name, v, c in plan:
            rows.setdefault(name, []).append(evaluate(models[v], v, te, norm, c, dev))
        print(f"seed {seed} done", flush=True)
    table = {name: {k: (float(np.mean([r[k] for r in rs])), float(np.std([r[k] for r in rs])))
                    for k in rs[0]} for name, rs in rows.items()}
    json.dump({"n_train": len(tr), "n_test": len(te), "seeds": SEEDS, "results_mean_std": table},
              open(f"{OUT_DIR}/compare_results_v2.json", "w"), indent=1)
    keys = list(next(iter(table.values())).keys())
    print("condition".ljust(38) + "".join(k.rjust(20) for k in keys))
    for name, r in table.items():
        print(name.ljust(38) + "".join(f"{r[k][0]:13.1f} ± {r[k][1]:4.1f}" for k in keys))

if __name__ == "__main__":
    main()
