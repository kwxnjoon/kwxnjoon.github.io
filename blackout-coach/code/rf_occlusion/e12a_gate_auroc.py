import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import json, os, sys, time
sys.dont_write_bytecode = True
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
import numpy as np
from sklearn.metrics import roc_auc_score
import e10b_eval as e10
h, s9 = e10.h, e10.s9
E10 = e10.OUT_DIR
e10.OUT_DIR = "/nonexistent_guard"

OUT_DIR = os.path.join(os.environ.get("OUT_DIR", "out"), "e12_trust_modality")
COUNT_IDX = 960
E6_JSON = f"{e10.FE}/e6_harness/results/e6_results.json"

def main():
    t0 = time.time()
    A23 = e10.matched_levels(json.load(open(f"{E10}/results/e10b_orig.json")))["matched"]["+23%"]["key"]
    FAULTS = {"empty": "e8", "drop50": "e8", "lower_del": "e8", "clutter": "e8", A23: "att"}
    raw = h.load_raw()
    tr, val, te = s9.split(raw, "cross40")
    w = np.concatenate([d["mmw"] for d in tr]); mu, sd = w.mean(0), w.std(0); sd = np.where(sd < 1e-3, 1.0, sd)
    nz = lambda a: np.clip((a - mu) / sd, -10, 10).astype(np.float32)
    clean = np.stack([d["mmw"] for d in te])
    V = {v: [] for v in FAULTS}
    for d in te:
        z8 = np.load(f"{e10.E8_CACHE}/{d['seq']}.npz"); za = np.load(f"{E10}/cache_att/{d['seq']}.npz")
        for v, src in FAULTS.items():
            V[v].append((z8 if src == "e8" else za)[v])
    V = {v: np.stack(a) for v, a in V.items()}
    KPt = np.stack([d["kp"] for d in te]); Nt, T = KPt.shape[0], KPt.shape[2]
    rm = h.make_masks(Nt, T, 0.5); y = rm.ravel()
    out = {"meta": {"A_23": A23, "mask": "h.make_masks(N, T, 0.5), rng seed 0", "actual_blocked_frac": float(rm.mean()),
                    "count_idx": COUNT_IDX, "count_train_mean": float(mu[COUNT_IDX]), "count_train_std": float(sd[COUNT_IDX]),
                    "n_steps": int(y.size), "scores": "gate=-mean gate, corr=mean|g*delta| mm, count=-raw count (clutter: |z|)"}}
    auc = lambda s: float(roc_auc_score(y, s.ravel()))
    res = {}
    for v in FAULTS:
        Rraw = np.where(rm[..., None], V[v], clean)
        cnt = Rraw[..., COUNT_IDX]
        s = np.abs((cnt - mu[COUNT_IDX]) / sd[COUNT_IDX]) if v == "clutter" else -cnt
        a = auc(s)
        res[v] = {"count": {"auroc": a, "auroc_dirfree": max(a, 1 - a),
                            "frac_visible_steps_zero_points": float((cnt[~rm] == 0).mean())}}
    for name in ("orig", "aug1", "aug2"):
        M = e10.load_set(name, "cross40")
        for v in FAULTS:
            Rc = nz(np.where(rm[..., None], V[v], clean))
            f = h.forward(M, KPt[:, 0], Rc, ("ours",))
            g = f["gate"].mean(-1); cm = 1000 * np.linalg.norm(f["corr"], axis=-1).mean(-1)
            ag, ac = auc(-g), auc(cm)
            res[v][name] = {"gate_auroc": ag, "gate_auroc_dirfree": max(ag, 1 - ag), "corr_auroc": ac,
                            "corr_auroc_dirfree": max(ac, 1 - ac), "gate_blocked": float(g[rm].mean()),
                            "gate_visible": float(g[~rm].mean()), "corr_mm_blocked": float(cm[rm].mean()),
                            "corr_mm_visible": float(cm[~rm].mean())}
        print(name, f"{time.time() - t0:.0f}s", flush=True)
    out["rf_fault_t50_cross40"] = res
    out["sanity_count_auroc_empty_is_1"] = res["empty"]["count"]["auroc"] == 1.0
    E6 = json.load(open(E6_JSON))
    out["camera_side_from_e6"] = {P: {c: {k: E6[P]["gate_correction"][c][k] for k in
                                          ("auroc_blocked_vs_visible_meangate", "auroc_blocked_vs_visible_corrmag")}
                                      for c in ("blackout25", "blackout50", "blackout75")} for P in h.PROTOS}
    out["camera_side_note"] = "E6 scores: mean gate and correction magnitude, positive sign, label = camera blackout step, orig models"
    os.makedirs(f"{OUT_DIR}/results", exist_ok=True)
    json.dump(out, open(f"{OUT_DIR}/results/e12a_gate_auroc.json", "w"), indent=1)
    print(json.dumps(res, indent=1)); print("sanity", out["sanity_count_auroc_empty_is_1"])

if __name__ == "__main__":
    main()
