import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import argparse, json, os, sys, time
sys.dont_write_bytecode = True
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
import numpy as np
import torch
FE = os.path.join(os.environ.get("OUT_DIR", "out"), "")
import step13_extra_eval as h
import step13b_stats as hb
import e8b_eval_rf_occlusion as e8b
import step14_final_system as s14
s9, s3, s4 = h.s9, h.s3, h.s4
s3.OUT_DIR = s3.CACHE = "/nonexistent_guard"
h.OUT_DIR = hb.OUT_DIR = s14.OUT_DIR = "/nonexistent_guard"

OUT_DIR = os.path.join(os.environ.get("OUT_DIR", "out"), "e10_rf_realistic")
E8 = f"{FE}/e8_rf_occlusion"
E8_CACHE = f"{E8}/cache"
E11 = os.path.join(os.environ.get("OUT_DIR", "out"), "e11_rf_aug")
E1 = f"{FE}/e1_centered"
e8b.OUT_DIR = E8
ATT = ["att0", "attp0p5", "attp1", "attp1p5", "attp2", "attp3", "attp4", "attp5", "attp6", "attp8", "attp10", "attp15", "attp20"]
ATT_DB = {k: float(k[4:].replace("p", ".")) if k != "att0" else 0.0 for k in ATT}
EXT = ["yaw0", "yawp5", "yawm5", "yawp10", "yawm10", "yawp15", "yawm15", "pitchp5", "pitchm5", "pitchp10", "pitchm10",
       "lat0", "latp10", "latm10", "latp20", "latm20", "latp30", "latm30", "depp30", "depm30"]
TARGETS = {"+7%": 0.07, "+23%": 0.23, "+37%": 0.37}
PROTOS = h.PROTOS
SETS = ["orig", "aug1", "aug2", "mmwc"]
dev = h.dev

def load_fusion(P, path_fmt):
    M = h.load_models(P); out = []
    for seed, (rgb, _, rfo) in zip((0, 1, 2), M):
        ck = torch.load(path_fmt.format(P=P, seed=seed), map_location=dev, weights_only=False)
        fus = s4.GatedMultiRF(s3.RGBNet().to(dev), [969], 0.3).to(dev); fus.load_state_dict(ck["fusion"]); fus.eval()
        out.append((rgb, fus, rfo))
    return out

def load_set(name, P):
    if name == "orig":
        return h.load_models(P)
    if name == "aug1":
        return e8b.load_aug_models(P, "e8aug") if P == "cross40" else load_fusion(P, E11 + "/models/models_e11v1_{P}_seed{seed}.pt")
    if name == "aug2":
        return load_fusion(P, E11 + "/models/models_e11v2_{P}_seed{seed}.pt")
    return s14.load_mmwc_models(P)

def conditions(name):
    if name == "mmwc":
        C = {"clean": (0, 0.0, 0, None, 0.0, 0)}
        for c, (ci, fr) in {**s3.conditions(), "blackout100": (0, 1.0)}.items():
            if c != "clean":
                C[f"CAM-{c}"] = (ci, fr, 0, None, 0.0, 0)
    else:
        C = e8b.rf_conditions()
        C["CAM-blackout100+rf_blackout100"] = (0, 1.0, 0, "empty", 1.0, 0)
    for a in ATT:
        C[a] = (0, 0.0, 0, a, 1.0, 0)
        C[f"{a}_t50"] = (0, 0.0, 0, a, 0.5, 0)
        C[f"CAM-dark+{a}"] = (2, 0.0, 0, a, 1.0, 0)
    for e in EXT:
        C[f"ext_{e}"] = (0, 0.0, 0, e, 1.0, 0)
    return C

def evaluate(name):
    t0 = time.time()
    raw = h.load_raw()
    key = "mmwc" if name == "mmwc" else "mmw"
    if name == "mmwc":
        for d in raw:
            d["mmwc"] = np.load(f"{E1}/cache_centered/{d['seq']}.npz")["mmwc"]
    C = conditions(name)
    report = {"meta": {"set": name, "conditions": {k: list(v) for k, v in C.items()},
                       "condition_tuple": "camera kp idx, camera frac, camera mask seed, rf variant, rf frac, rf mask seed",
                       "gpu": torch.cuda.get_device_name(0), "ensemble": "mean pose of seeds 0,1,2", "radar_key": key}}
    for P in PROTOS:
        tr, val, te = s9.split(raw, P)
        w = np.concatenate([d[key] for d in tr]); mu, sd = w.mean(0), w.std(0); sd = np.where(sd < 1e-3, 1.0, sd)
        nz = lambda a: np.clip((a - mu) / sd, -10, 10).astype(np.float32)
        Rt = np.stack([nz(d[key]) for d in te])
        V = {}
        sub = "c" if name == "mmwc" else ""
        for d in te:
            za = np.load(f"{OUT_DIR}/cache_att{sub}/{d['seq']}.npz"); ze = np.load(f"{OUT_DIR}/cache_ext{sub}/{d['seq']}.npz")
            assert np.array_equal(za["att0"], d[key]) and np.array_equal(ze["yaw0"], d[key])
            for a in ATT:
                V.setdefault(a, []).append(nz(za[a]))
            for e in EXT:
                V.setdefault(e, []).append(nz(ze[e]))
            if name != "mmwc":
                z = np.load(f"{E8_CACHE}/{d['seq']}.npz"); assert np.array_equal(z["clean"], d[key])
                for v in e8b.VARIANTS:
                    V.setdefault(v, []).append(nz(z[v]))
        V = {v: np.stack(a) for v, a in V.items()}
        M = load_set(name, P)
        KPt = np.stack([d["kp"] for d in te]); Gt = np.stack([d["gt"] for d in te]).astype(np.float64)
        Nt, T = KPt.shape[0], KPt.shape[2]
        R = {"n_test": Nt}
        store = {"subj": np.array([d["subj"] for d in te]), "seq": np.array([d["seq"] for d in te])}

        if name in ("orig", "mmwc"):
            z = np.load(f"{h.N9}/results/preds_s9_{P}_mmw.npz" if name == "orig" else f"{E1}/results/preds_s10_{P}_mmwc.npz")
            f = h.forward(M, KPt[:, 0], Rt)
            rep = {"RGB|clean": float(np.abs(f["rgb"] - z["RGB|clean"]).max()),
                   "RGB+RF|clean": float(np.abs(f["ours"] - z["RGB+RF|clean"]).max()),
                   "RF only|-": float(np.abs(f["rf"] - z["RF only|-"]).max())}
            assert max(rep.values()) < 1e-3, rep
            R["repro_max_abs_diff_m"] = rep
        res = {}
        for c, (ci, cfr, cseed, v, rfr, rseed) in C.items():
            cm = e8b.masks(Nt, T, cfr, cseed) if cfr > 0 else np.zeros((Nt, T), bool)
            X = h.cond_input(KPt, ci, cm)
            rm = e8b.masks(Nt, T, rfr, rseed) if v else np.zeros((Nt, T), bool)
            Rc = np.where(rm[..., None], V[v], Rt) if v else Rt
            f = h.forward(M, X, Rc)
            r = {}
            for k in ("rgb", "ours", "rf"):
                e = 1000 * np.linalg.norm(f[k] - Gt, axis=-1)
                store[f"mpjpe|{c}|{k}"] = e.mean((1, 2)).astype(np.float32)
                store[f"lower|{c}|{k}"] = e[..., s3.LOWER].mean((1, 2)).astype(np.float32)
                r[k] = {"mpjpe": float(e.mean()), "lower": float(e[..., s3.LOWER].mean())}
            cmag = 1000 * np.linalg.norm(f["corr"], axis=-1).mean(-1); g = f["gate"].mean(-1)
            r["corr_mm_all"] = float(cmag.mean()); r["gate_all"] = float(g.mean())
            if rm.any() and (~rm).any():
                r.update({"corr_mm_rf_blocked": float(cmag[rm].mean()), "corr_mm_rf_visible": float(cmag[~rm].mean()),
                          "gate_rf_blocked": float(g[rm].mean()), "gate_rf_visible": float(g[~rm].mean())})
            r["actual_rf_blocked_frac"] = float(rm.mean()); r["actual_cam_blocked_frac"] = float(cm.mean())
            r["ours_minus_rgb_mpjpe"] = r["ours"]["mpjpe"] - r["rgb"]["mpjpe"]
            res[c] = r
        R["results"] = res
        R["no_harm_violations_ours_gt_rgb"] = {c: r["ours_minus_rgb_mpjpe"] for c, r in res.items() if r["ours_minus_rgb_mpjpe"] > 0}
        report[P] = R
        np.savez_compressed(f"{OUT_DIR}/results/e10b_{name}_{P}.npz", **store)
        print(name, P, f"{time.time() - t0:.0f}s", flush=True)
        for c in ["clean", "attp4", "attp8", "attp4_t50", "ext_latp30", "ext_yawp10"]:
            r = res[c]; print(f"  {c:16s} RGB {r['rgb']['mpjpe']:.2f} RF {r['rf']['mpjpe']:.2f} ours {r['ours']['mpjpe']:.2f}", flush=True)
        del V
    json.dump(report, open(f"{OUT_DIR}/results/e10b_{name}.json", "w"), indent=1)

def matched_levels(orig):
    rf = {a: orig["cross40"]["results"][a]["rf"]["mpjpe"] for a in ATT}
    r = {a: rf[a] / rf["att0"] - 1 for a in ATT}
    out = {"rf_only_mpjpe_cross40": rf, "r": r, "matched": {}}
    for t, v in TARGETS.items():
        a = min(ATT, key=lambda k: abs(r[k] - v))
        out["matched"][t] = {"key": a, "A_dB": ATT_DB[a], "r": r[a], "target": v}
    return out

def pooled_mean(rep, c, k, m="mpjpe"):
    n = np.array([rep[P]["n_test"] for P in PROTOS[1:]]); v = np.array([rep[P]["results"][c][k][m] for P in PROTOS[1:]])
    return float((n * v).sum() / n.sum())

def summarize():
    J = {s: json.load(open(f"{OUT_DIR}/results/e10b_{s}.json")) for s in SETS}
    ML = matched_levels(J["orig"])
    A = {t: v["key"] for t, v in ML["matched"].items()}

    rep = {}
    for s, f, protos in [("aug1", "e8b_aug.json", ["cross40"]), ("orig", "e8b_orig.json", PROTOS)]:
        E = json.load(open(f"{E8}/results/{f}")); d = {}
        for P in protos:
            for c, r in E[P]["results"].items():
                for k in ("rgb", "ours", "rf"):
                    d[f"{P}|{c}|{k}"] = abs(J[s][P]["results"][c][k]["mpjpe"] - r[k]["mpjpe"])
        rep[f"{s}_vs_{f}"] = {"max_abs_diff_mm": max(d.values()), "argmax": max(d, key=d.get), "n": len(d),
                              "examples": {c: [J[s]["cross40"]["results"][c]["ours"]["mpjpe"], E["cross40"]["results"][c]["ours"]["mpjpe"]]
                                           for c in ("rf_blackout100", "CAM-blackout100", "clean")}}
    e7 = json.load(open(f"{FE}/e7_final_system/results/e7_results.json"))
    rep["mmwc_clean_cross40_vs_e7"] = {"e10b": J["mmwc"]["cross40"]["results"]["clean"]["ours"]["mpjpe"],
                                       "e7": e7["cross40"]["mean"]["clean"]["ours_mmwc"]["mpjpe"],
                                       "e10b_loeo_pooled": pooled_mean(J["mmwc"], "clean", "ours"),
                                       "e7_loeo_pooled": e7["groups"]["loeo_pooled"]["mean"]["clean"]["ours_mmwc"]["mpjpe"]}
    rep["mmwc_repro_vs_preds_s10_m"] = {P: J["mmwc"][P]["repro_max_abs_diff_m"] for P in PROTOS}
    rep["orig_repro_vs_preds_s9_m"] = {P: J["orig"][P]["repro_max_abs_diff_m"] for P in PROTOS}
    json.dump({"matched_levels": ML, "reproduction": rep}, open(f"{OUT_DIR}/results/e10b_matched.json", "w"), indent=1)

    rows = [("clean", "clean")] + [(f"att {t} ({A[t]})", A[t]) for t in TARGETS] + \
           [(f"att {t} t50 ({A[t]}_t50)", f"{A[t]}_t50") for t in TARGETS] + \
           [(c, c) for c in ["rf_blackout25", "rf_blackout50", "rf_blackout100", "rf_lower_del50", "rf_clutter",
                             "ext_yawp10", "ext_yawm10", "ext_latp30", "ext_latm30", "ext_depp30", "ext_pitchp10"]] + \
           [(f"CAM-dark+att {t} ({A[t]})", f"CAM-dark+{A[t]}") for t in TARGETS] + \
           [(c, c) for c in ["CAM-occluded", "CAM-dark", "CAM-blackout25", "CAM-blackout50", "CAM-blackout75", "CAM-blackout100",
                             "CAM-blackout100+rf_blackout100"]]
    tab = {}
    for grp in ("cross40", "loeo_pooled"):
        g = lambda s, c, k: (J[s]["cross40"]["results"][c][k]["mpjpe"] if grp == "cross40" else pooled_mean(J[s], c, k)) \
            if c in J[s]["cross40"]["results"] else None
        tab[grp] = {lab: {"camera": g("orig", c, "rgb"), "rf_only": g("orig", c, "rf"), "orig": g("orig", c, "ours"),
                          "aug1": g("aug1", c, "ours"), "aug2": g("aug2", c, "ours"), "mmwc": g("mmwc", c, "ours"),
                          "rf_only_mmwc": g("mmwc", c, "rf")} for lab, c in rows}

    noreg = {grp: {c: {s: tab[grp][c][s] - tab[grp][c]["orig"] for s in ("aug1", "aug2")}
                   for c in ["clean", "CAM-occluded", "CAM-dark", "CAM-blackout25", "CAM-blackout50", "CAM-blackout75", "CAM-blackout100"]}
             for grp in tab}

    Z = {s: {P: dict(np.load(f"{OUT_DIR}/results/e10b_{s}_{P}.npz")) for P in PROTOS} for s in SETS}
    def seqv(s, grp, c, k):
        if grp == "cross40":
            return Z[s]["cross40"][f"mpjpe|{c}|{k}"], Z[s]["cross40"]["subj"]
        return (np.concatenate([Z[s][P][f"mpjpe|{c}|{k}"] for P in PROTOS[1:]]),
                np.concatenate([Z[s][P]["subj"] for P in PROTOS[1:]]))
    for s in SETS:
        for P in PROTOS:
            assert np.array_equal(Z[s][P]["seq"], Z["orig"][P]["seq"])
    stats = {"meta": {"method": "step13b compare(a, b, subj): diff = b - a, subject bootstrap 10000 seed 0, exact sign flip",
                      "note": "internal only, no multiplicity correction", "matched": A}}
    cmpc = [c for _, c in rows]
    for grp in ("cross40", "loeo_pooled"):
        out = {}
        for c in cmpc:
            for s in ("orig", "aug1", "aug2"):
                if f"mpjpe|{c}|ours" in Z[s]["cross40"]:
                    a, sj = seqv(s, grp, c, "rgb"); b, _ = seqv(s, grp, c, "ours")
                    out[f"{c} | {s} ours vs camera"] = hb.compare(a, b, sj)
            for s in ("aug1", "aug2"):
                if f"mpjpe|{c}|ours" in Z[s]["cross40"]:
                    a, sj = seqv("orig", grp, c, "ours"); b, _ = seqv(s, grp, c, "ours")
                    out[f"{c} | {s} vs orig"] = hb.compare(a, b, sj)
            if f"mpjpe|{c}|ours" in Z["mmwc"]["cross40"]:
                a, sj = seqv("orig", grp, c, "ours"); b, _ = seqv("mmwc", grp, c, "ours")
                out[f"{c} | mmwc vs orig"] = hb.compare(a, b, sj)
        stats[grp] = out
    json.dump(stats, open(f"{OUT_DIR}/results/e10b_stats.json", "w"), indent=1)
    json.dump({"matched": ML["matched"], "table_mpjpe_mm": tab, "no_regression_aug_minus_orig_mm": noreg},
              open(f"{OUT_DIR}/results/e10b_table.json", "w"), indent=1)
    f = lambda x: "-" if x is None else f"{x:.2f}"
    L = ["# E10b main table (MPJPE mm, seed ensemble). Source: results/e10b_<set>.json", "",
         "Matched levels: " + ", ".join(f"{t} -> {v['key']} (A={v['A_dB']} dB, r={100 * v['r']:.1f}%)" for t, v in ML["matched"].items()), ""]
    for grp in tab:
        L += [f"## {grp}", "", "| condition | camera | RF-only | orig | aug1 | aug2 | mmwc | RF-only mmwc |", "|---|---|---|---|---|---|---|---|"]
        for lab, v in tab[grp].items():
            L.append(f"| {lab} | " + " | ".join(f(v[k]) for k in ("camera", "rf_only", "orig", "aug1", "aug2", "mmwc", "rf_only_mmwc")) + " |")
        L.append("")
    open(f"{OUT_DIR}/results/e10b_table.md", "w").write("\n".join(L))
    print("\n".join(L)); print(json.dumps(rep, indent=1)); print(json.dumps(noreg, indent=1))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=SETS)
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    summarize() if a.summarize else evaluate(a.set)
