import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import json, os, sys, time
sys.dont_write_bytecode = True
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
import numpy as np
import torch
import step13_extra_eval as e6
import step13b_stats as e6b
s3, s4, s9 = e6.s3, e6.s4, e6.s9
s3.OUT_DIR = s3.CACHE = "/nonexistent_guard"
e6.OUT_DIR = e6b.OUT_DIR = "/nonexistent_guard"

OUT_DIR = os.path.join(os.environ.get("OUT_DIR", "out"), "e7_final_system")
E1 = os.path.join(os.environ.get("OUT_DIR", "out"), "e1_centered")
FRESH = ["S29", "S30", "S39", "S40"]
PROTOS = e6.PROTOS
dev = e6.dev

def load_mmwc_models(P):
    M = []
    for seed in (0, 1, 2):
        ck = torch.load(f"{E1}/models/models_s10_{P}_mmwc_seed{seed}.pt", map_location=dev, weights_only=False)
        rgb = s3.RGBNet().to(dev); rgb.load_state_dict(ck["rgb"]); rgb.eval()
        fus = s4.GatedMultiRF(s3.RGBNet().to(dev), [969], 0.3).to(dev); fus.load_state_dict(ck["fusion"]); fus.eval()
        rfo = s4.RFOnly([969], 0.3).to(dev); rfo.load_state_dict(ck["rf"]); rfo.eval()
        M.append((rgb, fus, rfo))
    return M

def normalise_key(tr, lists, key):
    w = np.concatenate([d[key] for d in tr]); mu, sd = w.mean(0), w.std(0); sd = np.where(sd < 1e-3, 1.0, sd)
    return [np.stack([np.clip((d[key] - mu) / sd, -10, 10).astype(np.float32) for d in l]) for l in lists]

def seq_metrics(P, G):
    e = np.linalg.norm(P - G, axis=-1)
    rom = []
    for p, g in zip(P, G):
        kp, kg = s4.knee_angles(p), s4.knee_angles(g)
        rom.append(np.abs(np.ptp(kp, 0) - np.ptp(kg, 0)).mean())
    return {"mpjpe": 1000 * e.mean((1, 2)), "lower": 1000 * e[..., s3.LOWER].mean((1, 2)), "knee_rom": np.array(rom)}

def main():
    t0 = time.time()
    raw = e6.load_raw()
    for d in raw:
        d["mmwc"] = np.load(f"{E1}/cache_centered/{d['seq']}.npz")["mmwc"]
    os.makedirs(f"{OUT_DIR}/results", exist_ok=True)
    conds = s3.conditions(); conds["blackout100"] = (0, 1.0)
    METH = ["RGB", "ours_mmw", "ours_mmwc", "radar_mmwc", "router_seq", "router_causal", "RGB_mmwc_run"]
    report = {"meta": {"router": "EXPLORATORY: tau chosen on VAL40 only, router idea came after seeing earlier test results",
                       "rf_window_steps": e6.RF_WIN, "ensemble": "mean pose of seeds 0,1,2",
                       "RGB": "step9 RGB nets (same as E6); RGB_mmwc_run = RGB nets trained inside the step10 mmwc run (reference only)",
                       "bootstrap": "paired subject cluster, 10000, seed 0 (step13b boot_ci_subj)",
                       "gpu": torch.cuda.get_device_name(0)}}
    perseq = {}
    for P in PROTOS:
        tr, val, te = s9.split(raw, P)
        Rv9, Rt9 = e6.normalise(tr, [val, te])
        Rvc, Rtc = normalise_key(tr, [val, te], "mmwc")
        M9, Mc = e6.load_models(P), load_mmwc_models(P)
        KPt = np.stack([d["kp"] for d in te]); Gt = np.stack([d["gt"] for d in te]).astype(np.float64)
        KPv = np.stack([d["kp"] for d in val]); Gv = np.stack([d["gt"] for d in val]).astype(np.float64)
        seqs = [d["seq"] for d in te]; Nt, T = KPt.shape[0], KPt.shape[2]
        z = np.load(f"{E1}/results/preds_s10_{P}_mmwc.npz")
        assert np.allclose(z["gt"], Gt)
        rad_t = e6.forward(Mc, KPt[:, 0], Rtc, ("rf",))["rf"]; rad_v = e6.forward(Mc, KPv[:, 0], Rvc, ("rf",))["rf"]

        repro = {"RF only|-": float(np.abs(rad_t - z["RF only|-"]).max())}
        for c in ["clean", "dark", "blackout75"]:
            ci, fr = conds[c]; f = e6.forward(Mc, e6.cond_input(KPt, ci, e6.make_masks(Nt, T, fr)), Rtc, ("rgb", "ours"))
            repro[f"RGB|{c}"] = float(np.abs(f["rgb"] - z[f"RGB|{c}"]).max())
            repro[f"RGB+RF|{c}"] = float(np.abs(f["ours"] - z[f"RGB+RF|{c}"]).max())
        print(P, "repro max abs diff (m)", repro, flush=True)
        assert max(repro.values()) < 1e-3, repro
        R = {"repro_max_abs_diff_m_vs_preds_s10": repro, "n_test": Nt, "n_val": len(val)}

        val_e = {"ours": [], "rf": [], "conf_seq": [], "conf_step": []}
        for c, (ci, fr) in s3.conditions().items():
            Xv = e6.cond_input(KPv, ci, e6.make_masks(len(val), T, fr)); fv = e6.forward(Mc, Xv, Rvc, ("ours",))
            val_e["ours"].append(e6.err_frame(fv["ours"], Gv)); val_e["rf"].append(e6.err_frame(rad_v, Gv))
            val_e["conf_seq"].append(e6.seq_conf(Xv)); val_e["conf_step"].append(e6.trailing_conf(Xv))
        vo, vr = np.stack(val_e["ours"]), np.stack(val_e["rf"])
        tau_seq = e6.choose_tau(np.stack(val_e["conf_seq"]), vo.mean(-1), vr.mean(-1))
        tau_step = e6.choose_tau(np.stack(val_e["conf_step"]), vo, vr)
        R["router_tau"] = {"sequence": tau_seq, "causal_trailing61": tau_step}

        R["mean"] = {}; R["frac_routed_test"] = {}
        for c, (ci, fr) in conds.items():
            X = e6.cond_input(KPt, ci, e6.make_masks(Nt, T, fr))
            f9 = e6.forward(M9, X, Rt9, ("rgb", "ours")); fc = e6.forward(Mc, X, Rtc, ("rgb", "ours"))
            us = e6.seq_conf(X) < tau_seq["tau"]; uc = e6.trailing_conf(X) < tau_step["tau"]
            preds = {"RGB": f9["rgb"], "ours_mmw": f9["ours"], "ours_mmwc": fc["ours"], "radar_mmwc": rad_t,
                     "router_seq": np.where(us[:, None, None, None], rad_t, fc["ours"]),
                     "router_causal": np.where(uc[..., None, None], rad_t, fc["ours"]), "RGB_mmwc_run": fc["rgb"]}
            R["frac_routed_test"][c] = {"seq": float(us.mean()), "causal": float(uc.mean())}
            R["mean"][c] = {}
            for m, p in preds.items():
                sm = seq_metrics(p, Gt)
                R["mean"][c][m] = {k: float(v.mean()) for k, v in sm.items()}
                for k, v in sm.items():
                    perseq.setdefault(P, {})[f"{c}|{m}|{k}"] = v
        perseq[P]["subj"] = np.array([d["subj"] for d in te])
        report[P] = R
        print(P, "done", f"{time.time() - t0:.0f}s", json.dumps({c: {m: round(R['mean'][c][m]['mpjpe'], 1) for m in METH} for c in ("dark", "blackout75")}), flush=True)

    groups = {"cross40": perseq["cross40"]}
    m = np.isin(perseq["cross40"]["subj"], FRESH)
    groups["cross40_fresh"] = {k: v[m] for k, v in perseq["cross40"].items()}
    groups["loeo_pooled"] = {k: np.concatenate([perseq[P][k] for P in PROTOS[1:]]) for k in perseq["loeo_E01"]}
    report["groups"] = {}
    for g, s in groups.items():
        out = {"n_seq": int(len(s["subj"])), "n_subj": int(len(set(s["subj"]))), "mean": {}, "compare": {}}
        for c in conds:
            out["mean"][c] = {mm: {k: float(s[f"{c}|{mm}|{k}"].mean()) for k in ("mpjpe", "lower", "knee_rom")} for mm in METH}
            for r in ("router_seq", "router_causal"):
                for base in ("RGB", "ours_mmw"):
                    for k in ("mpjpe", "lower", "knee_rom"):
                        a, b = s[f"{c}|{base}|{k}"], s[f"{c}|{r}|{k}"]; d = (b - a).astype(np.float64)
                        out["compare"][f"{c}|{r}_vs_{base}|{k}"] = {"base_mean": float(a.mean()), "router_mean": float(b.mean()),
                            "diff_mean": float(d.mean()), "ci95_subject_bootstrap": e6b.boot_ci_subj(d, s["subj"])}
        report["groups"][g] = out
    json.dump(report, open(f"{OUT_DIR}/results/e7_results.json", "w"), indent=1)
    print("saved", f"{time.time() - t0:.0f}s")

if __name__ == "__main__":
    main()
