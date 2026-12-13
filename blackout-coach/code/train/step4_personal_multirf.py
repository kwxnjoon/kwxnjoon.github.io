import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import argparse
import glob
import json
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn as nn

import step3_gated_fusion as s3

P_MOD_DROP = 0.3
KNEES = [(1, 2, 3), (4, 5, 6)]

def knee_angles(x):
    out = []
    for h, k, a in KNEES:
        u, v = x[:, h] - x[:, k], x[:, a] - x[:, k]
        c = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-9)
        out.append(np.degrees(np.arccos(np.clip(c, -1, 1))))
    return np.stack(out, -1)

class MultiRFEncoder(nn.Module):
    def __init__(self, dims, p_drop):
        super().__init__()
        self.encs = nn.ModuleList([s3.TCN(d, p_drop=p_drop) for d in dims])

    def forward(self, rfs, keep):
        hs = [enc(x) * keep[:, g, None, None] for g, (enc, x) in enumerate(zip(self.encs, rfs))]
        n = keep.sum(1).clamp(min=1)[:, None, None]
        return sum(hs) / n

class RFOnly(nn.Module):
    def __init__(self, dims, p_drop):
        super().__init__()
        self.enc = MultiRFEncoder(dims, p_drop)
        self.head = nn.Conv1d(s3.HID, 51, 1)

    def forward(self, rfs, keep):
        B, T = rfs[0].shape[:2]
        return self.head(self.enc(rfs, keep)).transpose(1, 2).reshape(B, T, 17, 3)

class GatedMultiRF(nn.Module):
    def __init__(self, rgb_net, dims, p_drop):
        super().__init__()
        self.rgb = rgb_net
        for p in self.rgb.parameters():
            p.requires_grad_(False)
        self.rf = MultiRFEncoder(dims, p_drop)
        self.mix = nn.Sequential(nn.Conv1d(2 * s3.HID + 17, s3.HID, 3, padding=1), nn.GELU())
        self.delta = nn.Conv1d(s3.HID, 51, 1)
        self.gate = nn.Conv1d(s3.HID, 17, 1)
        nn.init.zeros_(self.delta.weight); nn.init.zeros_(self.delta.bias)

    def forward(self, rgb, rfs, keep):
        self.rgb.eval()
        pose_rgb, h_r = self.rgb(rgb)
        B, T = rgb.shape[:2]
        conf = rgb.reshape(B, T, 17, 3)[..., 2].transpose(1, 2)
        h = self.mix(torch.cat([h_r, self.rf(rfs, keep), conf], 1))
        delta = self.delta(h).transpose(1, 2).reshape(B, T, 17, 3)
        g = torch.sigmoid(self.gate(h)).transpose(1, 2)[..., None]
        return pose_rgb + g * delta

def action_id(seq):
    return int(seq.split("_")[2][1:])

def split(data, args):
    test_subj = s3.TEST_SUBJ + s3.E02_TEST
    val_subj = s3.VAL_SUBJ + s3.E02_VAL
    if args.protocol == "cross":
        tr = [d for d in data if d["subj"] not in val_subj + test_subj]
        val = [d for d in data if d["subj"] in val_subj]
        te = [d for d in data if d["subj"] in test_subj]
    else:
        target = val_subj + test_subj
        enroll = lambda d: d["subj"] in target and action_id(d["seq"]) % 2 == 1
        tr = [d for d in data if d["subj"] not in target or enroll(d)]
        val = [d for d in data if d["subj"] in val_subj and not enroll(d)]
        te = [d for d in data if d["subj"] in test_subj and not enroll(d)]
    return tr, val, te

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rf", default="mmw+amp,damp,pdiff")
    ap.add_argument("--protocol", choices=["cross", "personal"], default="personal")
    ap.add_argument("--envs", default="E01,E02")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--w_acc", type=float, default=1.0)
    ap.add_argument("--wifi_drop", type=float, default=0.3)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    groups = [g.split(",") for g in args.rf.split("+")]
    kp_paths = sorted(p for e in args.envs.split(",") for p in glob.glob(f"{s3.KP_DIR}/{e}_*.npz"))
    with Pool(16) as pool:
        paths = pool.map(s3.build_cache, kp_paths)
    data = []
    for p in paths:
        z = np.load(p)
        name = p.split("/")[-1][:-4]
        data.append(dict(seq=name, subj=name.split("_")[1], kp=z["kp"], gt=z["gt"],
                         rf=[np.concatenate([z[f] for f in g], -1) for g in groups]))
    tr, val, te = split(data, args)
    ev = te if args.final else val
    for gi in range(len(groups)):
        w = np.concatenate([d["rf"][gi] for d in tr])
        mu, sd = w.mean(0), w.std(0)
        sd = np.where(sd < 1e-3, 1.0, sd)
        for d in data:
            d["rf"][gi] = np.clip((d["rf"][gi] - mu) / sd, -10, 10).astype(np.float32)
    dev = "cuda"
    dims = [g.shape[1] for g in tr[0]["rf"]]
    G = len(groups)
    rf_t = {id(l): [torch.tensor(np.stack([d["rf"][gi] for d in l]), device=dev) for gi in range(G)]
            for l in (tr, val, te)}
    drop_rng = {"gen": np.random.default_rng(0)}

    def rf_of(idx, mode, data=None):
        lst = tr if mode == "train" else data
        rfs = [t[idx] for t in rf_t[id(lst)]]
        if mode == "train" and G > 1:
            keep = (drop_rng["gen"].random((len(idx), G)) >= P_MOD_DROP).astype(np.float32)
            keep[keep.sum(1) == 0, drop_rng["gen"].integers(0, G)] = 1.0
        else:
            keep = np.ones((len(idx), G), np.float32)
        return rfs, torch.tensor(keep, device=dev)

    fwd_rgb = lambda m, rgb, idx, mode, data=None: m(rgb)[0]
    fwd_fus = lambda m, rgb, idx, mode, data=None: m(rgb, *rf_of(idx, mode, data))
    fwd_rf = lambda m, rgb, idx, mode, data=None: m(*rf_of(idx, mode, data))

    print(f"protocol {args.protocol}, rf {groups}, train {len(tr)}, val {len(val)}, test {len(te)}, "
          f"eval on {'TEST' if args.final else 'VAL'}", flush=True)
    rows = {}

    def record(key, model, fwd, conds):
        for name, r in s3.evaluate(model, fwd, ev, conds, dev).items():
            rows.setdefault(f"{name} | {key}", []).append(r)

    def knee_metrics(model, fwd, cond):
        model.eval(); errs, roms = [], []
        with torch.no_grad():
            for k, d in enumerate(ev):
                rgb = torch.tensor(d["kp"][cond][None], device=dev)
                p = fwd(model, rgb, [k], "eval", data=ev)[0].cpu().numpy()
                kp, kg = knee_angles(p), knee_angles(d["gt"])
                errs.append(np.abs(kp - kg).mean())
                roms.append(np.abs(np.ptp(kp, 0) - np.ptp(kg, 0)).mean())
        return float(np.mean(errs)), float(np.mean(roms))

    for seed in [int(x) for x in args.seeds.split(",")]:
        torch.manual_seed(seed); drop_rng["gen"] = np.random.default_rng(seed)
        rgb_net = s3.RGBNet().to(dev)
        rgb_net, _ = s3.fit(rgb_net, rgb_net.parameters(), tr, val, fwd_rgb, args.epochs, 1e-3, 1e-2, seed, dev, args.w_acc)
        fus = GatedMultiRF(rgb_net, dims, args.wifi_drop).to(dev)
        fus, _ = s3.fit(fus, [p for p in fus.parameters() if p.requires_grad], tr, val, fwd_fus, args.epochs, 1e-3, 1e-2, seed, dev, args.w_acc)
        rfo = RFOnly(dims, args.wifi_drop).to(dev)
        rfo, _ = s3.fit(rfo, rfo.parameters(), tr, val, fwd_rf, args.epochs, 1e-3, 1e-2, seed, dev, args.w_acc)
        conds = s3.conditions()
        record("RGB", rgb_net, fwd_rgb, conds)
        record(f"RGB + RF[{args.rf}]", fus, fwd_fus, conds)
        record(f"RF only [{args.rf}]", rfo, fwd_rf, {"-": (0, 0.0)})
        for key, m, f in [("RGB", rgb_net, fwd_rgb), (f"RGB + RF[{args.rf}]", fus, fwd_fus)]:
            for cname, ci in [("clean", 0), ("dark", 2)]:
                ke, kr = knee_metrics(m, f, ci)
                rows.setdefault(f"knee {cname} | {key}", []).append({"knee angle err": ke, "knee ROM err": kr})
        ke, kr = knee_metrics(rfo, fwd_rf, 0)
        rows.setdefault(f"knee - | RF only [{args.rf}]", []).append({"knee angle err": ke, "knee ROM err": kr})
        torch.save({"rgb": rgb_net.state_dict(), "fusion": fus.state_dict(), "rf": rfo.state_dict(),
                    "args": vars(args)}, f"{s3.OUT_DIR}/models_{args.tag}_seed{seed}.pt")
        print(f"seed {seed} done", flush=True)
    table = {k: {m: (float(np.mean([r[m] for r in v])), float(np.std([r[m] for r in v]))) for m in v[0]}
             for k, v in rows.items()}
    json.dump({"args": vars(args), "eval_split": "test" if args.final else "val", "results_mean_std": table},
              open(f"{s3.OUT_DIR}/results_{args.tag}.json", "w"), indent=1)
    for k in sorted(table):
        print(k.ljust(52) + "  ".join(f"{m} {v[0]:.1f}±{v[1]:.1f}" for m, v in table[k].items()))

if __name__ == "__main__":
    main()
