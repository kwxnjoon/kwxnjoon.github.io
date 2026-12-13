import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import argparse
import glob
import json
import os
from multiprocessing import Pool

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn

ROOT = os.environ.get("MMFI_ROOT", "data/MMFi")
KP_DIR = os.path.join(os.environ.get("OUT_DIR", "out"), "rgb_wifi_compare/kp2d")
OUT_DIR = os.path.join(os.environ.get("OUT_DIR", "out"), "rgb_wifi_gated")
CACHE = f"{OUT_DIR}/cache"
LOWER = [1, 2, 3, 4, 5, 6]
VAL_SUBJ, TEST_SUBJ = ["S08"], ["S09", "S10"]
E02_TEST = ["S19", "S20"]
E02_VAL = ["S18"]
HID = 256
BLACKOUT_LEVELS = [0.25, 0.5, 0.75]

def interp_nonfinite(a):
    a = a.reshape(-1, a.shape[-1])
    t = np.arange(a.shape[-1])
    for row in a:
        bad = ~np.isfinite(row)
        if bad.any():
            row[bad] = np.interp(t[bad], t[~bad], row[~bad])
    return a

def zscore_t(x):
    return (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-6)

MMW_RANGE = [(1.5, 4.5), (-1.2, 1.2), (-1.2, 1.4)]
MMW_BINS = (6, 8, 10)

def mmwave_features(seq, frames, stride):

    feats = []
    for f in frames:
        pts = [np.fromfile(f"{ROOT}/{seq}/mmwave/frame{i:03d}.bin", dtype=np.float64).reshape(-1, 5)
               for i in range(f, min(f + stride, 298))]
        p = np.concatenate(pts) if pts else np.zeros((0, 5))
        cnt, _ = np.histogramdd(p[:, :3], bins=MMW_BINS, range=MMW_RANGE)
        dop, _ = np.histogramdd(p[:, :3], bins=MMW_BINS, range=MMW_RANGE, weights=p[:, 4])
        if len(p):
            stats = np.r_[len(p), p[:, :3].mean(0), p[:, :3].std(0), np.abs(p[:, 4]).mean(), p[:, 3].mean()]
        else:
            stats = np.zeros(9)
        feats.append(np.r_[cnt.ravel(), dop.ravel(), stats])
    return np.stack(feats)

def build_cache(kp_path):
    name = os.path.basename(kp_path)[:-4]
    out = f"{CACHE}/{name}.npz"
    if os.path.exists(out):
        z = dict(np.load(out))
        if "mmw" not in z:
            frames = np.load(kp_path)["frames"]
            z["mmw"] = mmwave_features(name.replace("_", "/"), frames, frames[1] - frames[0]).astype(np.float32)
            np.savez(out, **z)
        return out
    seq = name.replace("_", "/")
    d = np.load(kp_path)
    frames = d["frames"]
    kp = d["kp"].copy()
    kp[..., 0] = kp[..., 0] / 640.0 - 0.5
    kp[..., 1] = kp[..., 1] / 480.0 - 0.5
    gt = np.load(f"{ROOT}/{seq}/ground_truth.npy")[frames - 1]
    gt = gt - gt[:, :1]
    mats = [sio.loadmat(f"{ROOT}/{seq}/wifi-csi/frame{i:03d}.mat") for i in range(1, 298)]
    amp = interp_nonfinite(np.concatenate([m["CSIamp"] for m in mats], -1))
    ph = np.concatenate([m["CSIphase"] for m in mats], -1)
    pd = ph[1:] - ph[:1]
    pd = np.concatenate([np.cos(pd), np.sin(pd)], 0).reshape(-1, ph.shape[-1])
    amp_z, pd_z = zscore_t(amp), zscore_t(pd)
    stride = frames[1] - frames[0]
    sl = [slice((f - 1) * 10, (f - 1 + stride) * 10) for f in frames]
    feats = {
        "amp": np.stack([amp_z[:, s].mean(-1) for s in sl]),
        "damp": np.stack([np.abs(np.diff(amp_z[:, s], axis=-1)).mean(-1) for s in sl]),
        "pdiff": np.stack([pd_z[:, s].mean(-1) for s in sl]),
        "mmw": mmwave_features(seq, frames, stride),
    }
    np.savez(out, kp=kp.reshape(3, len(frames), -1).astype(np.float32), gt=gt.astype(np.float32),
             **{k: v.astype(np.float32) for k, v in feats.items()})
    return out

def load(paths, feats):
    data = []
    for p in paths:
        z = np.load(p)
        name = os.path.basename(p)[:-4]
        data.append(dict(seq=name, subj=name.split("_")[1], kp=z["kp"], gt=z["gt"],
                         wifi=np.concatenate([z[f] for f in feats], -1)))
    return data

class TCN(nn.Module):
    def __init__(self, d_in, hid=HID, n_layers=4, p_drop=0.0):
        super().__init__()
        self.inp = nn.Sequential(nn.Dropout(p_drop), nn.Linear(d_in, hid))
        self.blocks = nn.ModuleList([nn.Sequential(nn.Conv1d(hid, hid, 5, padding=2 * 2 ** i, dilation=2 ** i),
                                                   nn.GELU(), nn.Dropout(p_drop)) for i in range(n_layers)])

    def forward(self, x):
        h = self.inp(x).transpose(1, 2)
        for b in self.blocks:
            h = h + b(h)
        return h

class RGBNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = TCN(51)
        self.head = nn.Conv1d(HID, 51, 1)

    def forward(self, rgb):
        h = self.enc(rgb)
        return self.head(h).transpose(1, 2).reshape(rgb.shape[0], rgb.shape[1], 17, 3), h

class WiFiOnly(nn.Module):
    def __init__(self, d_wifi, p_drop):
        super().__init__()
        self.enc = TCN(d_wifi, p_drop=p_drop)
        self.head = nn.Conv1d(HID, 51, 1)

    def forward(self, wifi):
        return self.head(self.enc(wifi)).transpose(1, 2).reshape(wifi.shape[0], wifi.shape[1], 17, 3)

class GatedFusion(nn.Module):
    def __init__(self, rgb_net, d_wifi, p_drop):
        super().__init__()
        self.rgb = rgb_net
        for p in self.rgb.parameters():
            p.requires_grad_(False)
        self.wifi = TCN(d_wifi, p_drop=p_drop)
        self.mix = nn.Sequential(nn.Conv1d(2 * HID + 17, HID, 3, padding=1), nn.GELU())
        self.delta = nn.Conv1d(HID, 51, 1)
        self.gate = nn.Conv1d(HID, 17, 1)
        nn.init.zeros_(self.delta.weight); nn.init.zeros_(self.delta.bias)

    def forward(self, rgb, wifi, return_gate=False):
        self.rgb.eval()
        pose_rgb, h_r = self.rgb(rgb)
        conf = rgb.reshape(rgb.shape[0], rgb.shape[1], 17, 3)[..., 2].transpose(1, 2)
        h = self.mix(torch.cat([h_r, self.wifi(wifi), conf], 1))
        B, T = rgb.shape[:2]
        delta = self.delta(h).transpose(1, 2).reshape(B, T, 17, 3)
        g = torch.sigmoid(self.gate(h)).transpose(1, 2)[..., None]
        self.last_corr = g * delta
        out = pose_rgb + self.last_corr
        return (out, g[..., 0]) if return_gate else out

def blackout_mask(T, frac, rng):

    m = np.zeros(T, bool)
    while m.mean() < frac:
        L = rng.integers(3, 11); s = rng.integers(0, T)
        m[s:s + L] = True
    return m

def apply_blackout(rgb, mask):
    rgb = rgb.copy(); rgb[mask] = 0.0
    return rgb

def sample_rgb(d, rng):

    rgb = d["kp"][rng.integers(0, 3)]
    if rng.random() < 0.5:
        rgb = apply_blackout(rgb, blackout_mask(len(rgb), rng.uniform(0.05, 0.75), rng))
    return rgb

def mpjpe(pred, gt):
    return torch.linalg.norm(pred - gt, dim=-1).mean()

def batches(n, rng, bs=16):
    return np.array_split(rng.permutation(n), max(1, n // bs))

def fit(model, params, tr, val, fwd, epochs, lr, wd, seed, dev, w_acc=0.0, w_ds=0.0):
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    gt = torch.tensor(np.stack([d["gt"] for d in tr]), device=dev)
    best, best_state = 1e9, None
    for ep in range(epochs):
        model.train()
        for idx in batches(len(tr), rng):
            rgb = torch.tensor(np.stack([sample_rgb(tr[i], rng) for i in idx]), device=dev)
            pred = fwd(model, rgb, idx, "train")
            loss = mpjpe(pred, gt[idx])
            if w_acc > 0:
                acc = lambda x: x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]
                loss = loss + w_acc * mpjpe(acc(pred), acc(gt[idx]))
            if w_ds > 0 and hasattr(model, "last_corr"):
                c = model.last_corr
                loss = loss + w_ds * torch.linalg.norm(c[:, 2:] - 2 * c[:, 1:-1] + c[:, :-2], dim=-1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        if (ep + 1) % 10 == 0:
            v = evaluate(model, fwd, val, {"clean": (0, 0.0), "blackout50": (0, 0.5)}, dev, seed=123)
            score = np.mean([r["MPJPE"] for r in v.values()])
            if score < best:
                best, best_state = score, {k: x.detach().clone() for k, x in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, best

def conditions():
    c = {"clean": (0, 0.0), "occluded": (1, 0.0), "dark": (2, 0.0)}
    c.update({f"blackout{int(100 * f)}": (0, f) for f in BLACKOUT_LEVELS})
    return c

@torch.no_grad()
def evaluate(model, fwd, data, conds, dev, seed=0):
    model.eval()
    res = {}
    for name, (ci, frac) in conds.items():
        rng = np.random.default_rng(seed)
        preds, gts, gates = [], [], []
        for k, d in enumerate(data):
            rgb = d["kp"][ci]
            if frac > 0:
                rgb = apply_blackout(rgb, blackout_mask(len(rgb), frac, rng))
            out = fwd(model, torch.tensor(rgb[None], device=dev), [k], "eval", data=data)
            preds.append(out[0].cpu().numpy()); gts.append(d["gt"])
        P, G = np.concatenate(preds), np.concatenate(gts)
        err = np.linalg.norm(P - G, axis=-1)
        acc = np.mean([np.linalg.norm(np.diff(p, 2, 0) - np.diff(g, 2, 0), axis=-1).mean() for p, g in zip(preds, gts)])
        res[name] = {"MPJPE": 1000 * err.mean(), "lower-body MPJPE": 1000 * err[:, LOWER].mean(),
                     "accel err": 1000 * acc}
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default="damp,pdiff")
    ap.add_argument("--wifi_drop", type=float, default=0.3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--w_ds", type=float, default=0.0, help="smoothness weight on the gated WiFi correction")
    ap.add_argument("--w_acc", type=float, default=0.0, help="acceleration loss weight, applied to all models")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--use_e02", action="store_true")
    ap.add_argument("--final", action="store_true", help="evaluate on the held-out test subjects")
    ap.add_argument("--tag", default="dev")
    args = ap.parse_args()
    os.makedirs(CACHE, exist_ok=True)
    kp_paths = sorted(glob.glob(f"{KP_DIR}/E01_*.npz"))
    if args.use_e02:
        kp_paths += sorted(glob.glob(f"{KP_DIR}/E02_*.npz"))
    with Pool(16) as pool:
        paths = pool.map(build_cache, kp_paths)
    feats = args.feats.split(",")
    data = load(paths, feats)
    test_subj = TEST_SUBJ + (E02_TEST if args.use_e02 else [])
    val_subj = VAL_SUBJ + (E02_VAL if args.use_e02 else [])
    tr = [d for d in data if d["subj"] not in val_subj + test_subj]
    val = [d for d in data if d["subj"] in val_subj]
    te = [d for d in data if d["subj"] in test_subj]
    ev = te if args.final else val
    w = np.concatenate([d["wifi"] for d in tr])
    mu, sd = w.mean(0), w.std(0)
    sd = np.where(sd < 1e-3, 1.0, sd)
    for d in data:
        d["wifi_n"] = np.clip((d["wifi"] - mu) / sd, -10, 10).astype(np.float32)
    dev = "cuda"
    wifi_t = {id(lst): torch.tensor(np.stack([d["wifi_n"] for d in lst]), device=dev) for lst in (tr, val, te)}

    def wifi_of(idx, mode, data=None):
        lst = tr if mode == "train" else data
        return wifi_t[id(lst)][idx]

    fwd_rgb = lambda m, rgb, idx, mode, data=None: m(rgb)[0]
    fwd_fus = lambda m, rgb, idx, mode, data=None: m(rgb, wifi_of(idx, mode, data))
    fwd_wifi = lambda m, rgb, idx, mode, data=None: m(wifi_of(idx, mode, data))

    print(f"train {len(tr)} seqs ({sorted({d['subj'] for d in tr})}), val {len(val)}, test {len(te)}, "
          f"eval on {'TEST' if args.final else 'VAL'}, wifi dim {tr[0]['wifi'].shape[1]}", flush=True)
    rows = {}
    for seed in [int(s) for s in args.seeds.split(",")]:
        torch.manual_seed(seed)
        rgb_net = RGBNet().to(dev)
        rgb_net, _ = fit(rgb_net, rgb_net.parameters(), tr, val, fwd_rgb, args.epochs, 1e-3, 1e-2, seed, dev, args.w_acc)
        fus = GatedFusion(rgb_net, tr[0]["wifi"].shape[1], args.wifi_drop).to(dev)
        fus, _ = fit(fus, [p for p in fus.parameters() if p.requires_grad], tr, val, fwd_fus, args.epochs, 1e-3, args.wd, seed, dev, args.w_acc, args.w_ds)
        wonly = WiFiOnly(tr[0]["wifi"].shape[1], args.wifi_drop).to(dev)
        wonly, _ = fit(wonly, wonly.parameters(), tr, val, fwd_wifi, args.epochs, 1e-3, args.wd, seed, dev, args.w_acc)
        for name, r in evaluate(rgb_net, fwd_rgb, ev, conditions(), dev).items():
            rows.setdefault(f"{name} | RGB", []).append(r)
        for name, r in evaluate(fus, fwd_fus, ev, conditions(), dev).items():
            rows.setdefault(f"{name} | RGB + RF[{args.feats}]", []).append(r)
        rows.setdefault(f"RF only [{args.feats}]", []).append(evaluate(wonly, fwd_wifi, ev, {"clean": (0, 0.0)}, dev)["clean"])
        torch.save({"rgb": rgb_net.state_dict(), "fusion": fus.state_dict(), "wifi": wonly.state_dict(),
                    "norm": (mu, sd), "args": vars(args)}, f"{OUT_DIR}/models_{args.tag}_seed{seed}.pt")
        print(f"seed {seed} done", flush=True)
    table = {k: {m: (float(np.mean([r[m] for r in v])), float(np.std([r[m] for r in v]))) for m in v[0]}
             for k, v in rows.items()}
    json.dump({"args": vars(args), "eval_split": "test" if args.final else "val", "results_mean_std": table},
              open(f"{OUT_DIR}/results_{args.tag}.json", "w"), indent=1)
    print("condition".ljust(44) + "".join(m.rjust(20) for m in next(iter(table.values()))))
    for k in sorted(table, key=lambda s: (s.split(" | ")[0], s)):
        print(k.ljust(44) + "".join(f"{v[0]:13.1f} ± {v[1]:4.1f}" for v in table[k].values()))

if __name__ == "__main__":
    main()
