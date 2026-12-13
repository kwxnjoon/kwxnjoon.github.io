import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import json, os, sys, time
sys.dont_write_bytecode = True
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
import step9_scaleup_crossenv as s9
s3, s4 = s9.s3, s9.s4
s3.OUT_DIR = s3.CACHE = "/nonexistent_guard"

OUT_DIR = os.path.join(os.environ.get("OUT_DIR", "out"), "e6_harness")
N9 = s9.N
PROTOS = ["cross40"] + [f"loeo_E0{k}" for k in range(1, 5)]
RF_WIN = 61
SHIFT = 49
SEG_LENS = [1, 3, 10, 20, 50]
dev = "cuda"

def load_raw():
    import glob
    paths = sorted(glob.glob(f"{s9.CACHE}/E0[1-4]_S*_A*[0-9].npz")); assert len(paths) == 1080
    data = []
    for p in paths:
        z = np.load(p); name = os.path.basename(p)[:-4]
        data.append(dict(seq=name, env=name[:3], subj=name.split("_")[1], kp=z["kp"], gt=z["gt"], mmw=z["mmw"]))
    return data

def normalise(tr, lists):
    w = np.concatenate([d["mmw"] for d in tr]); mu, sd = w.mean(0), w.std(0); sd = np.where(sd < 1e-3, 1.0, sd)
    return [np.stack([np.clip((d["mmw"] - mu) / sd, -10, 10).astype(np.float32) for d in l]) for l in lists]

def load_models(P):
    M = []
    for seed in (0, 1, 2):
        ck = torch.load(f"{N9}/models/models_s9_{P}_mmw_seed{seed}.pt", map_location=dev, weights_only=False)
        rgb = s3.RGBNet().to(dev); rgb.load_state_dict(ck["rgb"]); rgb.eval()
        fus = s4.GatedMultiRF(s3.RGBNet().to(dev), [969], 0.3).to(dev); fus.load_state_dict(ck["fusion"]); fus.eval()
        rfo = s4.RFOnly([969], 0.3).to(dev); rfo.load_state_dict(ck["rf"]); rfo.eval()
        M.append((rgb, fus, rfo))
    return M

@torch.no_grad()
def forward(M, X, R, need=("rgb", "ours", "rf")):
    xt = torch.tensor(X, device=dev); rt = torch.tensor(R, device=dev); B, T = X.shape[:2]
    keep = torch.ones(B, 1, device=dev); acc = {}
    for rgb, fus, rfo in M:
        r = {}
        if "rgb" in need:
            r["rgb"] = rgb(xt)[0]
        if "ours" in need:
            pose_rgb, h_r = fus.rgb(xt)
            conf = xt.reshape(B, T, 17, 3)[..., 2].transpose(1, 2)
            h = fus.mix(torch.cat([h_r, fus.rf([rt], keep), conf], 1))
            delta = fus.delta(h).transpose(1, 2).reshape(B, T, 17, 3)
            g = torch.sigmoid(fus.gate(h)).transpose(1, 2)[..., None]
            r["ours"] = pose_rgb + g * delta; r["corr"] = g * delta; r["gate"] = g[..., 0]
        if "rf" in need:
            r["rf"] = rfo([rt], keep)
        for k, v in r.items():
            acc.setdefault(k, []).append(v.cpu().numpy().astype(np.float64))
    return {k: np.mean(v, 0) for k, v in acc.items()}

def make_masks(N, T, frac, seglen=None):
    if frac <= 0:
        return np.zeros((N, T), bool)
    if frac >= 1:
        return np.ones((N, T), bool)
    rng = np.random.default_rng(0); out = []
    for _ in range(N):
        if seglen is None:
            out.append(s3.blackout_mask(T, frac, rng))
        else:
            m = np.zeros(T, bool)
            while m.mean() < frac:
                s = rng.integers(0, T); m[s:s + seglen] = True
            out.append(m)
    return np.stack(out)

def cond_input(kp, ci, mask):
    X = kp[:, ci].copy(); X[mask] = 0.0
    return X

def nodet(X):
    return X[..., 2::3].sum(-1) == 0

def interp_steps(A, bad):
    A = A.copy(); t = np.arange(A.shape[1])
    for n in range(A.shape[0]):
        b = bad[n]
        if b.any() and (~b).any():
            flat = A[n].reshape(A.shape[1], -1)
            for j in range(flat.shape[1]):
                flat[b, j] = np.interp(t[b], t[~b], flat[~b, j])
            A[n] = flat.reshape(A[n].shape)
    return A

def err_frame(P, G):
    return 1000 * np.linalg.norm(P - G, axis=-1).mean(-1)

def seq_conf(X):
    return X[..., 2::3].mean((1, 2))

def trailing_conf(X):
    c = X[..., 2::3].mean(-1); cs = np.cumsum(np.pad(c, ((0, 0), (1, 0))), 1); T = c.shape[1]
    t = np.arange(T); lo = np.maximum(0, t - RF_WIN + 1)
    return (cs[:, t + 1] - cs[:, lo]) / (t + 1 - lo)

def choose_tau(conf, e_ours, e_rad):
    c = conf.ravel(); d = (e_rad - e_ours).ravel(); o = np.argsort(c, kind="stable"); cs, ds = c[o], d[o]
    cand = np.unique(cs); k = np.searchsorted(cs, cand, side="left")
    cum = np.r_[0.0, np.cumsum(ds)]
    tot = (e_ours.sum() + cum[k]) / c.size
    b = int(np.argmin(tot)); best = tot[b]
    lo = float(cand[b - 1]) if b > 0 else None
    return {"tau": float(cand[b]), "interval_open_closed": [lo, float(cand[b])], "val_mean_mpjpe": float(best),
            "val_mean_mpjpe_ours_only": float(e_ours.mean()), "val_mean_mpjpe_radar_only": float(e_rad.mean()),
            "n_candidates": int(cand.size), "frac_routed_val": float(k[b] / c.size)}

def main():
    t0 = time.time()
    raw = load_raw()
    os.makedirs(f"{OUT_DIR}/results", exist_ok=True)
    conds = s3.conditions(); conds["blackout100"] = (0, 1.0)
    report = {"meta": {"rf_window_steps": RF_WIN, "shift": SHIFT, "seg_lens": SEG_LENS,
                       "router": "EXPLORATORY, tau chosen on VAL40 only", "ensemble": "mean pose of seeds 0,1,2",
                       "gpu": torch.cuda.get_device_name(0)}}
    for P in PROTOS:
        tr, val, te = s9.split(raw, P)
        Rv, Rt = normalise(tr, [val, te])
        M = load_models(P)
        KPt = np.stack([d["kp"] for d in te]); Gt = np.stack([d["gt"] for d in te]).astype(np.float64)
        KPv = np.stack([d["kp"] for d in val]); Gv = np.stack([d["gt"] for d in val]).astype(np.float64)
        seqs = [d["seq"] for d in te]; subj = np.array([d["subj"] for d in te]); env = np.array([d["env"] for d in te])
        ps = np.load(f"{N9}/results/perseq_s9_{P}_mmw.npz"); assert list(ps["seq"]) == seqs
        Nt, T = KPt.shape[0], KPt.shape[2]
        R = {"meta": {"n_test": Nt, "n_val": len(val)}}
        store = {"subj": subj, "env": env, "seq": np.array(seqs)}
        rad_t = forward(M, KPt[:, 0], Rt, ("rf",))["rf"]; rad_v = forward(M, KPv[:, 0], Rv, ("rf",))["rf"]

        z = np.load(f"{N9}/results/preds_s9_{P}_mmw.npz"); repro = {}
        repro["RF only|-"] = float(np.abs(rad_t - z["RF only|-"]).max())
        for c in ["clean", "dark", "blackout75"]:
            ci, fr = conds[c]; f = forward(M, cond_input(KPt, ci, make_masks(Nt, T, fr)), Rt, ("rgb", "ours"))
            repro[f"RGB|{c}"] = float(np.abs(f["rgb"] - z[f"RGB|{c}"]).max())
            repro[f"RGB+RF|{c}"] = float(np.abs(f["ours"] - z[f"RGB+RF|{c}"]).max())
        print(P, "repro max abs diff (m)", repro, flush=True)

        assert max(repro.values()) < 1e-3, repro
        R["repro_max_abs_diff_m"] = repro

        e_t = {}; masks = {}
        val_e = {"ours": [], "rf": [], "conf_seq": [], "conf_step": []}
        for c, (ci, fr) in conds.items():
            mk = make_masks(Nt, T, fr); masks[c] = mk
            X = cond_input(KPt, ci, mk); f = forward(M, X, Rt, ("rgb", "ours"))
            nd = nodet(X)
            X2 = interp_steps(X, nd); p2 = forward(M, X2, Rt, ("rgb",))["rgb"]
            p3 = interp_steps(f["rgb"], nd)
            hs = np.where(nd[..., None, None], rad_t, f["rgb"])
            meth = {"RGB": f["rgb"], "ours": f["ours"], "radar_only": rad_t, "interp2d_kp+RGB": p2,
                    "interp3d_RGBpred": p3, "hard_switch": hs, "average_RGB_radar": 0.5 * (f["rgb"] + rad_t)}
            for k, p in meth.items():
                e_t[f"{c}|{k}"] = err_frame(p, Gt)
            e_t[f"{c}|_conf_seq"] = seq_conf(X); e_t[f"{c}|_conf_step"] = trailing_conf(X)
            e_t[f"{c}|_nodet"] = nd
            if c in ("clean", "dark", "blackout75"):
                store[f"pred|{c}|RGB"] = f["rgb"].astype(np.float32); store[f"pred|{c}|ours"] = f["ours"].astype(np.float32)
            if c in s3.conditions():
                Xv = cond_input(KPv, ci, make_masks(len(val), T, fr)); fv = forward(M, Xv, Rv, ("ours",))
                val_e["ours"].append(err_frame(fv["ours"], Gv)); val_e["rf"].append(err_frame(rad_v, Gv))
                val_e["conf_seq"].append(seq_conf(Xv)); val_e["conf_step"].append(trailing_conf(Xv))
        store["pred|-|radar_only"] = rad_t.astype(np.float32)
        vo, vr = np.stack(val_e["ours"]), np.stack(val_e["rf"])
        tau_seq = choose_tau(np.stack(val_e["conf_seq"]), vo.mean(-1), vr.mean(-1))
        tau_step = choose_tau(np.stack(val_e["conf_step"]), vo, vr)
        R["router_tau"] = {"sequence": tau_seq, "causal_trailing61": tau_step}
        for c in conds:
            use = e_t[f"{c}|_conf_seq"] < tau_seq["tau"]
            e_t[f"{c}|router_seq"] = np.where(use[:, None], e_t[f"{c}|radar_only"], e_t[f"{c}|ours"])
            us = e_t[f"{c}|_conf_step"] < tau_step["tau"]
            e_t[f"{c}|router_causal"] = np.where(us, e_t[f"{c}|radar_only"], e_t[f"{c}|ours"])
            R.setdefault("router_frac_routed_test", {})[c] = {"seq": float(use.mean()), "causal": float(us.mean())}
        R["baselines_mpjpe"] = {c: {k.split("|")[1]: float(v.mean()) for k, v in e_t.items()
                                    if k.startswith(c + "|") and not k.split("|")[1].startswith("_")} for c in conds}
        R["nodet_frac"] = {c: float(e_t[f"{c}|_nodet"].mean()) for c in conds}
        R["actual_blocked_frac"] = {c: float(masks[c].mean()) for c in conds}
        for k, v in e_t.items():
            if not k.split("|")[1].startswith("_conf"):
                store[f"frame|{k}"] = v.astype(np.float32)
        for c in conds:
            store[f"mask|{c}"] = masks[c]

        idx = {s: i for i, s in enumerate(seqs)}
        def partner(s):
            e, sj, a = s.split("_"); n = int(sj[1:]); n2 = n + 1 if n % 2 else n - 1
            return f"{e}_S{n2:02d}_{a}"
        def nextact(s):
            e, sj, a = s.split("_"); return f"{e}_{sj}_A{int(a[1:]) % 27 + 1:02d}"
        shuf = {"own": Rt, "time_shift49": np.roll(Rt, SHIFT, axis=1),
                "partner_subject": Rt[[idx[partner(s)] for s in seqs]], "next_action": Rt[[idx[nextact(s)] for s in seqs]],
                "zero": np.zeros_like(Rt)}
        R["shuffle_mpjpe"] = {}
        for c in ["clean", "dark", "blackout75"]:
            ci, fr = conds[c]; X = cond_input(KPt, ci, masks[c]); R["shuffle_mpjpe"][c] = {"RGB": float(e_t[f"{c}|RGB"].mean())}
            for k, Rs in shuf.items():
                e = err_frame(forward(M, X, Rs, ("ours",))["ours"], Gt).mean(-1)
                R["shuffle_mpjpe"][c][k] = float(e.mean()); store[f"seq|shuffle|{c}|{k}"] = e.astype(np.float32)
        R["shuffle_partner_rule"] = "odd/even subject pair in the same room and action (S09<->S10, ...); loeo uses the same rule"

        GA = {}
        for c in ["clean", "occluded", "dark", "blackout25", "blackout50", "blackout75"]:
            ci, fr = conds[c]; f = forward(M, cond_input(KPt, ci, masks[c]), Rt, ("ours",))
            cm = 1000 * np.linalg.norm(f["corr"], axis=-1); gm = f["gate"]
            r = {"corr_mm_mean": float(cm.mean()), "gate_mean": float(gm.mean()),
                 "corr_mm_per_joint": cm.mean((0, 1)).tolist(), "corr_mm_lower_joints": float(cm[..., s3.LOWER].mean()),
                 "corr_mm_per_env": {e: float(cm[env == e].mean()) for e in sorted(set(env))}}
            if fr > 0:
                b = masks[c]
                r.update({"corr_mm_blocked": float(cm[b].mean()), "corr_mm_visible": float(cm[~b].mean()),
                          "corr_mm_per_joint_blocked": cm[b].mean(0).tolist(), "corr_mm_per_joint_visible": cm[~b].mean(0).tolist(),
                          "gate_blocked": float(gm[b].mean()), "gate_visible": float(gm[~b].mean()),
                          "auroc_blocked_vs_visible_meangate": float(roc_auc_score(b.ravel(), gm.mean(-1).ravel())),
                          "auroc_blocked_vs_visible_corrmag": float(roc_auc_score(b.ravel(), cm.mean(-1).ravel()))})
            GA[c] = r
            if c in ("clean", "dark", "blackout75"):
                store[f"corrmag|{c}"] = cm.astype(np.float16); store[f"gate|{c}"] = gm.astype(np.float16)
        R["gate_correction"] = GA

        def run(name, ci, mk):
            f = forward(M, cond_input(KPt, ci, mk), Rt, ("rgb", "ours"))
            for k, p in [("RGB", f["rgb"]), ("ours", f["ours"])]:
                store[f"seq|{name}|{k}"] = err_frame(p, Gt).mean(-1).astype(np.float32)
            return {"RGB": float(store[f"seq|{name}|RGB"].mean()), "ours": float(store[f"seq|{name}|ours"].mean()),
                    "actual_blocked_frac": float(mk.mean())}
        store["seq|-|radar_only"] = err_frame(rad_t, Gt).mean(-1).astype(np.float32)
        R["radar_only_mpjpe"] = float(store["seq|-|radar_only"].mean())
        R["degradation_curve"] = {f"{fr:.1f}": run(f"curve{fr:.1f}", 0, make_masks(Nt, T, fr)) for fr in np.round(np.arange(0, 1.01, 0.1), 1)}
        R["combined"] = {f"{cn}+blackout{int(100 * fr)}": run(f"{cn}+blackout{int(100 * fr)}", ci, make_masks(Nt, T, fr))
                         for cn, ci in [("dark", 2), ("occluded", 1)] for fr in (0.25, 0.5, 0.75)}
        R["segment_length_50pct"] = {str(L): run(f"seglen{L}", 0, make_masks(Nt, T, 0.5, L)) for L in SEG_LENS}
        report[P] = R
        np.savez_compressed(f"{OUT_DIR}/results/e6_{P}.npz", **store)
        print(P, "done", f"{time.time() - t0:.0f}s", json.dumps(R["baselines_mpjpe"]["blackout75"]), flush=True)
    json.dump(report, open(f"{OUT_DIR}/results/e6_results.json", "w"), indent=1)

if __name__ == "__main__":
    main()
