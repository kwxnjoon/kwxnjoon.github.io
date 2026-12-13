import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import argparse, glob, json, os, sys
sys.dont_write_bytecode = True
import numpy as np
import torch
G = os.path.join(os.environ.get("OUT_DIR", "out"), "rgb_wifi_gated")
import step3_gated_fusion as s3
import step4_personal_multirf as s4
s3.OUT_DIR = s3.CACHE = "/nonexistent_guard"
OLD = os.path.join(os.environ.get("OUT_DIR", "out"), "scaleup_crossenv")
CACHE = f"{OLD}/cache"
OUT_DIR = N = os.path.join(os.environ.get("OUT_DIR", "out"), "e5_causal")
VAL40 = ["S08", "S18", "S28", "S38"]
TEST40 = ["S09", "S10", "S19", "S20", "S29", "S30", "S39", "S40"]
FRESH = ["S29", "S30", "S39", "S40"]

def make_causal(model):

    for m in model.modules():
        if isinstance(m, torch.nn.Conv1d) and m.kernel_size[0] > 1 and not getattr(m, "_causal", False):
            left = (m.kernel_size[0] - 1) * m.dilation[0]
            m.padding = (0,); m._causal = True
            m.register_forward_pre_hook(lambda mod, inp, left=left: (torch.nn.functional.pad(inp[0], (left, 0)),))
    return model

def causal_unit_test(dev="cpu", T=99, t0=40):

    torch.manual_seed(0); dims = [969]
    rgb_net = make_causal(s3.RGBNet()); fus = make_causal(s4.GatedMultiRF(rgb_net, dims, 0.3)); rfo = make_causal(s4.RFOnly(dims, 0.3))
    torch.nn.init.normal_(fus.delta.weight)
    for m in (rgb_net, fus, rfo):
        m.eval()
    g = torch.Generator().manual_seed(0)
    rgb = torch.randn(2, T, 51, generator=g); rf = [torch.randn(2, T, 969, generator=g)]; keep = torch.ones(2, 1)
    rgb2, rf2 = rgb.clone(), [rf[0].clone()]
    rgb2[:, t0:] = torch.randn(2, T - t0, 51, generator=g); rf2[0][:, t0:] = torch.randn(2, T - t0, 969, generator=g)
    with torch.no_grad():
        res = {"rgb": (rgb_net(rgb)[0], rgb_net(rgb2)[0]), "fusion": (fus(rgb, rf, keep), fus(rgb2, rf2, keep)),
               "rf_only": (rfo(rf, keep), rfo(rf2, keep))}
    out = {k: {"max_abs_diff_before_t0": float((a[:, :t0] - b[:, :t0]).abs().max()),
               "max_abs_diff_after_t0": float((a[:, t0:] - b[:, t0:]).abs().max()), "out_shape": list(a.shape)} for k, (a, b) in res.items()}
    assert all(v["max_abs_diff_before_t0"] == 0.0 and v["max_abs_diff_after_t0"] > 0 for v in out.values()), out
    return out

def split(data, P):
    if P == "cross40":
        tr = [d for d in data if d["subj"] not in VAL40 + TEST40]
        val = [d for d in data if d["subj"] in VAL40]
        te = [d for d in data if d["subj"] in TEST40]
        exp = (28, 756, 108, 216)
    else:
        held = P.split("_")[1]
        te = [d for d in data if d["env"] == held]
        val = [d for d in data if d["env"] != held and d["subj"] in VAL40]
        tr = [d for d in data if d["env"] != held and d["subj"] not in VAL40]
        assert held not in {d["env"] for d in tr + val}
        exp = (27, 729, 81, 270)
    S = lambda l: {d["subj"] for d in l}
    assert not (S(tr) & S(val) or S(tr) & S(te) or S(val) & S(te))
    assert (len(S(tr)), len(tr), len(val), len(te)) == exp, (len(S(tr)), len(tr), len(val), len(te))
    return tr, val, te

@torch.no_grad()
def eval_seq(model, fwd, data, conds, dev, seed=0):

    model.eval(); out = {}
    for name, (ci, frac) in conds.items():
        rng = np.random.default_rng(seed)
        rec = {k: [] for k in ["mpjpe", "lower", "accel", "knee_ang", "knee_rom"]}; preds = []
        for k, d in enumerate(data):
            rgb = d["kp"][ci]
            if frac > 0:
                rgb = s3.apply_blackout(rgb, s3.blackout_mask(len(rgb), frac, rng))
            p = fwd(model, torch.tensor(rgb[None], device=dev), [k], "eval", data=data)[0].cpu().numpy()
            g = d["gt"]; e = np.linalg.norm(p - g, axis=-1)
            rec["mpjpe"].append(1000 * e.mean()); rec["lower"].append(1000 * e[:, s3.LOWER].mean())
            rec["accel"].append(1000 * np.linalg.norm(np.diff(p, 2, 0) - np.diff(g, 2, 0), axis=-1).mean())
            kp, kg = s4.knee_angles(p), s4.knee_angles(g)
            rec["knee_ang"].append(np.abs(kp - kg).mean()); rec["knee_rom"].append(np.abs(np.ptp(kp, 0) - np.ptp(kg, 0)).mean())
            preds.append(p)
        out[name] = ({k: np.array(v) for k, v in rec.items()}, np.stack(preds))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True, choices=["cross40"] + [f"loeo_E0{k}" for k in range(1, 5)])
    ap.add_argument("--rf", default="mmw")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--w_acc", type=float, default=1.0)
    ap.add_argument("--wifi_drop", type=float, default=0.3)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    res_path = f"{N}/results/results_{args.tag}.json"
    assert not os.path.exists(res_path), "result exists; refusing to overwrite"
    groups = [g.split(",") for g in args.rf.split("+")]
    paths = sorted(glob.glob(f"{CACHE}/E0[1-4]_S*_A*[0-9].npz")); assert len(paths) == 1080
    data = []
    for p in paths:
        z = np.load(p); name = os.path.basename(p)[:-4]
        data.append(dict(seq=name, env=name[:3], subj=name.split("_")[1], kp=z["kp"], gt=z["gt"],
                         rf=[np.concatenate([z[f] for f in g], -1) for g in groups]))
    tr, val, te = split(data, args.protocol)
    ev = te if args.final else val
    norm_diag = {}
    for gi in range(len(groups)):
        w = np.concatenate([d["rf"][gi] for d in tr])
        mu, sd_raw = w.mean(0), w.std(0)
        sd = np.where(sd_raw < 1e-3, 1.0, sd_raw)
        clip = {}
        for nm, lst in [("train", tr), ("val", val), ("test", te)]:
            zz = np.concatenate([(d["rf"][gi] - mu) / sd for d in lst]); clip[nm] = float((np.abs(zz) > 10).mean())
        norm_diag["+".join(groups[gi])] = {"n_dims": int(w.shape[1]), "n_sd_floored": int((sd_raw < 1e-3).sum()), "clip_frac": clip}
        for d in data:
            d["rf"][gi] = np.clip((d["rf"][gi] - mu) / sd, -10, 10).astype(np.float32)
    split_info = {"protocol": args.protocol, "train_subj": sorted({d["subj"] for d in tr}), "val_subj": sorted({d["subj"] for d in val}),
                  "test_subj": sorted({d["subj"] for d in te}), "n_seq": {"train": len(tr), "val": len(val), "test": len(te)}}
    print(json.dumps(split_info), json.dumps(norm_diag), flush=True)
    unit = causal_unit_test(); print("causal unit test", json.dumps(unit), flush=True)
    if args.dry_run:
        return
    dev = "cuda"
    dims = [d.shape[1] for d in tr[0]["rf"]]; Gn = len(groups)
    rf_t = {id(l): [torch.tensor(np.stack([d["rf"][gi] for d in l]), device=dev) for gi in range(Gn)] for l in (tr, val, te)}
    drop_rng = {"gen": np.random.default_rng(0)}

    def rf_of(idx, mode, data=None):
        lst = tr if mode == "train" else data
        rfs = [t[idx] for t in rf_t[id(lst)]]
        if mode == "train" and Gn > 1:
            keep = (drop_rng["gen"].random((len(idx), Gn)) >= s4.P_MOD_DROP).astype(np.float32)
            keep[keep.sum(1) == 0, drop_rng["gen"].integers(0, Gn)] = 1.0
        else:
            keep = np.ones((len(idx), Gn), np.float32)
        return rfs, torch.tensor(keep, device=dev)

    fwd_rgb = lambda m, rgb, idx, mode, data=None: m(rgb)[0]
    fwd_fus = lambda m, rgb, idx, mode, data=None: m(rgb, *rf_of(idx, mode, data))
    fwd_rf = lambda m, rgb, idx, mode, data=None: m(*rf_of(idx, mode, data))
    conds = s3.conditions()
    MODELS = ["RGB", "RGB+RF", "RF only"]
    perseq = {}; preds_avg = {}; selection = {}
    for seed in [int(x) for x in args.seeds.split(",")]:
        torch.manual_seed(seed); drop_rng["gen"] = np.random.default_rng(seed)
        rgb_net = make_causal(s3.RGBNet()).to(dev)
        rgb_net, v_rgb = s3.fit(rgb_net, rgb_net.parameters(), tr, val, fwd_rgb, args.epochs, 1e-3, 1e-2, seed, dev, args.w_acc)
        fus = make_causal(s4.GatedMultiRF(rgb_net, dims, args.wifi_drop)).to(dev)
        fus, v_fus = s3.fit(fus, [p for p in fus.parameters() if p.requires_grad], tr, val, fwd_fus, args.epochs, 1e-3, 1e-2, seed, dev, args.w_acc)
        rfo = make_causal(s4.RFOnly(dims, args.wifi_drop)).to(dev)
        rfo, v_rf = s3.fit(rfo, rfo.parameters(), tr, val, fwd_rf, args.epochs, 1e-3, 1e-2, seed, dev, args.w_acc)
        vd_r = eval_seq(rgb_net, fwd_rgb, val, {"dark": conds["dark"]}, dev)["dark"][1]
        vd_f = eval_seq(fus, fwd_fus, val, {"dark": conds["dark"]}, dev)["dark"][1]
        selection[f"seed{seed}"] = {"best_val": {"RGB": float(v_rgb), "RGB+RF": float(v_fus), "RF only": float(v_rf)},
                                    "val_dark_mean_correction_mm": float(1000 * np.linalg.norm(vd_f - vd_r, axis=-1).mean())}
        for mname, m, f, cs in [("RGB", rgb_net, fwd_rgb, conds), ("RGB+RF", fus, fwd_fus, conds), ("RF only", rfo, fwd_rf, {"-": (0, 0.0)})]:
            for cname, (rec, P) in eval_seq(m, f, ev, cs, dev).items():
                for k, v in rec.items():
                    perseq.setdefault(f"{mname}|{cname}|{k}", []).append(v)
                if cname in ("clean", "dark", "blackout75", "-"):
                    preds_avg.setdefault(f"{mname}|{cname}", []).append(P)
        torch.save({"rgb": rgb_net.state_dict(), "fusion": fus.state_dict(), "rf": rfo.state_dict(), "args": vars(args)},
                   f"{N}/models/models_{args.tag}_seed{seed}.pt")
        print(f"seed {seed} done {selection[f'seed{seed}']}", flush=True)
    subj = np.array([d["subj"] for d in ev]); env = np.array([d["env"] for d in ev])
    def table(mask):
        t = {}
        for key, v in perseq.items():
            mname, cname, met = key.split("|")
            per_seed = [float(x[mask].mean()) for x in v]
            t.setdefault(f"{cname} | {mname}", {})[met] = [float(np.mean(per_seed)), float(np.std(per_seed))]
        return t
    out = {"meta": {"args": vars(args), "hyper_source": "unchanged from step4_personal_multirf.py / step3_gated_fusion.py",
                    "gpu": torch.cuda.get_device_name(0)},
           "causal_unit_test": unit, "split": split_info, "norm_diag": norm_diag, "selection": selection,
           "eval_split": "test" if args.final else "val", "results_mean_std": table(np.ones(len(ev), bool))}
    if args.protocol == "cross40":
        out["results_fresh"] = table(np.isin(subj, FRESH)); out["results_old4"] = table(~np.isin(subj, FRESH))
    out["per_subject_mpjpe"] = {s: {k.split("|")[0] + " | " + k.split("|")[1]: float(np.mean([x[subj == s].mean() for x in v]))
                                    for k, v in perseq.items() if k.endswith("|mpjpe")} for s in sorted(set(subj))}
    json.dump(out, open(res_path, "w"), indent=1)
    np.savez(f"{N}/results/perseq_{args.tag}.npz", subj=subj, env=env, seq=np.array([d["seq"] for d in ev]),
             **{k: np.stack(v) for k, v in perseq.items()})
    np.savez_compressed(f"{N}/results/preds_{args.tag}.npz", gt=np.stack([d["gt"] for d in ev]),
                        **{k: np.mean(v, 0) for k, v in preds_avg.items()})
    for k in sorted(out["results_mean_std"]):
        print(k.ljust(30), "  ".join(f"{m} {v[0]:.1f}±{v[1]:.1f}" for m, v in out["results_mean_std"][k].items()))

if __name__ == "__main__":
    main()
