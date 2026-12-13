import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import argparse, glob, json, os, sys, time
sys.dont_write_bytecode = True
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
import numpy as np
import torch
import step9_scaleup_crossenv as s9
s3, s4 = s9.s3, s9.s4
s3.OUT_DIR = s3.CACHE = "/nonexistent_guard"

OUT_DIR = os.path.join(os.environ.get("OUT_DIR", "out"), "e11_rf_aug")
E8_CACHE = os.path.join(os.environ.get("OUT_DIR", "out"), "e8_rf_occlusion/cache")
VARIANT_SETS = {"v1": ["empty", "lower_del", "upper_del", "drop25", "drop50", "drop75", "drop90"]}
VARIANT_SETS["v2"] = VARIANT_SETS["v1"] + ["clutter", "drop50_clutter"]
P_RF_AUG = 0.5
P_WHOLE = 0.5

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--protocol", default="cross40")
    ap.add_argument("--variants", choices=["v1", "v2"], required=True)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    if args.tag is None: args.tag = f"e11{args.variants}"
    TRAIN_VARIANTS = VARIANT_SETS[args.variants]
    out = f"{OUT_DIR}/models/models_{args.tag}_{args.protocol}_seed{args.seed}.pt"
    assert not os.path.exists(out), "exists; refusing to overwrite"
    t0 = time.time(); dev = "cuda"
    paths = sorted(glob.glob(f"{s9.CACHE}/E0[1-4]_S*_A*[0-9].npz")); assert len(paths) == 1080
    data = []
    for p in paths:
        z = np.load(p); name = os.path.basename(p)[:-4]
        data.append(dict(seq=name, env=name[:3], subj=name.split("_")[1], kp=z["kp"], gt=z["gt"], mmw=z["mmw"]))
    tr, val, te = s9.split(data, args.protocol)
    w = np.concatenate([d["mmw"] for d in tr]); mu, sd = w.mean(0), w.std(0); sd = np.where(sd < 1e-3, 1.0, sd)
    nz = lambda a: np.clip((a - mu) / sd, -10, 10).astype(np.float32)
    rf_t = {id(l): torch.tensor(np.stack([nz(d["mmw"]) for d in l]), device=dev) for l in (tr, val, te)}
    var_t = torch.tensor(np.stack([np.stack([nz(np.load(f"{E8_CACHE}/{d['seq']}.npz")[v]) for v in TRAIN_VARIANTS]) for d in tr]),
                         device=dev)
    T = var_t.shape[2]
    rng_aug = np.random.default_rng(1000 + args.seed)
    stats = {"n_calls": 0, "n_aug": 0, "blocked_steps": 0, "steps": 0}

    def rf_of(idx, mode, data=None):
        if mode != "train":
            r = rf_t[id(data)][idx]
        else:
            r = rf_t[id(tr)][idx].clone()
            for j, i in enumerate(idx):
                stats["n_calls"] += 1; stats["steps"] += T
                if rng_aug.random() < P_RF_AUG:
                    v = rng_aug.integers(0, len(TRAIN_VARIANTS))
                    m = np.ones(T, bool) if rng_aug.random() < P_WHOLE else s3.blackout_mask(T, rng_aug.uniform(0.05, 1.0), rng_aug)
                    mt = torch.tensor(m, device=dev)
                    r[j, mt] = var_t[i, v, mt]
                    stats["n_aug"] += 1; stats["blocked_steps"] += int(m.sum())
        return [r], torch.ones(len(idx), 1, device=dev)

    fwd_fus = lambda m, rgb, idx, mode, data=None: m(rgb, *rf_of(idx, mode, data))
    torch.manual_seed(args.seed)
    ck = torch.load(f"{s9.N}/models/models_s9_{args.protocol}_mmw_seed{args.seed}.pt", map_location=dev, weights_only=False)
    rgb_net = s3.RGBNet().to(dev); rgb_net.load_state_dict(ck["rgb"])
    fus = s4.GatedMultiRF(rgb_net, [969], 0.3).to(dev)
    fus, v_fus = s3.fit(fus, [p for p in fus.parameters() if p.requires_grad], tr, val, fwd_fus, 200, 1e-3, 1e-2, args.seed, dev, 1.0)
    torch.save({"fusion": fus.state_dict(), "args": vars(args), "best_val": float(v_fus), "aug_stats": stats,
                "train_variants": TRAIN_VARIANTS}, out)
    print(json.dumps({"seed": args.seed, "best_val": float(v_fus), "orig_best_val": None, "aug_stats": stats,
                      "time_s": time.time() - t0}), flush=True)

if __name__ == "__main__":
    main()
