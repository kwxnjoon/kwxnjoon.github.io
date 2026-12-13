import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import base64, json, os, sys
sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch

G = os.path.join(os.environ.get("OUT_DIR", "out"), "rgb_wifi_gated")
N = os.path.join(os.environ.get("OUT_DIR", "out"), "scaleup_crossenv")
E1 = os.path.join(os.environ.get("OUT_DIR", "out"), "e1_centered")
E7 = os.path.join(os.environ.get("OUT_DIR", "out"), "e7_final_system/results/e7_results.json")
import step3_gated_fusion as s3
import step4_personal_multirf as s4
import step9_scaleup_crossenv as s9
s3.OUT_DIR = s3.CACHE = "/nonexistent_guard"

OUT_DIR = os.path.join(os.environ.get("OUT_DIR", "out"), "demo/export")
RES = f"{E1}/results/results_s10_cross40_mmwc.json"
MODELS = [f"{E1}/models/models_s10_cross40_mmwc_seed{s}.pt" for s in (0, 1, 2)]

def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()

def main():
    torch.set_num_threads(16)
    old = json.load(open(f"{OUT_DIR}/demo_data.json"))
    paths = sorted(f"{N}/cache/{f}" for f in os.listdir(f"{N}/cache") if f.endswith(".npz") and f.startswith("E0"))
    assert len(paths) == 1080
    data = []
    for p in paths:
        z = np.load(p); name = os.path.basename(p)[:-4]
        data.append(dict(seq=name, env=name[:3], subj=name.split("_")[1], kp=z["kp"], gt=z["gt"],
                         mmwc=np.load(f"{E1}/cache_centered/{name}.npz")["mmwc"]))
    tr, val, te = s9.split(data, "cross40")
    w = np.concatenate([d["mmwc"] for d in tr]); mu, sd_raw = w.mean(0), w.std(0)
    ref = json.load(open(RES))["norm_diag"]["mmwc"]
    n_floor = int((sd_raw < 1e-3).sum())
    assert n_floor == ref["n_sd_floored"] == 190 and w.shape[1] == ref["n_dims"], (n_floor, ref)
    sd = np.where(sd_raw < 1e-3, 1.0, sd_raw)
    clip_test = float((np.abs(np.concatenate([(d["mmwc"] - mu) / sd for d in te])) > 10).mean())
    assert abs(clip_test - ref["clip_frac"]["test"]) < 1e-9, (clip_test, ref["clip_frac"]["test"])
    byname = {d["seq"]: d for d in te}

    nets = []
    for m in MODELS:
        ck = torch.load(m, map_location="cpu", weights_only=False)
        fus = s4.GatedMultiRF(s3.RGBNet(), [969], 0.3); fus.load_state_dict(ck["fusion"]); fus.eval()
        rfo = s4.RFOnly([969], 0.3); rfo.load_state_dict(ck["rf"]); rfo.eval()
        nets.append((fus, rfo))
    fus = nets[0][0]

    @torch.no_grad()
    def run(kp, h_rf):
        x = torch.tensor(kp[None])
        pose_rgb, h_r = fus.rgb(x)
        conf = x.reshape(1, -1, 17, 3)[..., 2].transpose(1, 2)
        h = fus.mix(torch.cat([h_r, h_rf, conf], 1))
        delta = fus.delta(h).transpose(1, 2).reshape(1, -1, 17, 3)
        g = torch.sigmoid(fus.gate(h)).transpose(1, 2)[..., None]
        out = pose_rgb + g * delta
        return pose_rgb[0].numpy(), out[0].numpy(), torch.linalg.norm(g * delta, dim=-1)[0].numpy()

    e7 = json.load(open(E7))
    tau = e7["cross40"]["router_tau"]["sequence"]["tau"]
    T = 99
    clips = []; tests = []
    for ci, c in enumerate(old["clips"]):
        d = byname[c["seq"]]
        rn = torch.tensor(np.clip((d["mmwc"] - mu) / sd, -10, 10).astype(np.float32)[None])
        with torch.no_grad():
            h_rf = fus.rf([rn], torch.ones(1, 1))
            full = fus(torch.tensor(d["kp"][2][None]), [rn], torch.ones(1, 1))[0].numpy()
            rad = np.mean([r([rn], torch.ones(1, 1))[0].numpy().astype(np.float64) for _, r in nets], 0)
        assert np.abs(full - run(d["kp"][2], h_rf)[1]).max() < 1e-6
        presets = {}
        for nm, p in c["presets"].items():
            m = np.zeros(T, bool); m[p["mask"]] = True
            kp = s3.apply_blackout(d["kp"][p["cond"]], m) if m.any() else d["kp"][p["cond"]]
            pr, po, corr = run(kp, h_rf)
            presets[nm] = {"cond": p["cond"], "mask": p["mask"], "rgb": b64(pr.astype(np.float16)),
                           "ours": b64(po.astype(np.float16)), "corr_mm": b64((1000 * corr).astype(np.float16)),
                           "seq_conf": float(kp[..., 2::3].mean())}
        c2 = dict(c, h_rf=b64(h_rf[0].numpy().T.astype(np.float16)), presets=presets,
                  radar_only=b64(rad.astype(np.float16)),
                  radar_only_lower_mm=float(1000 * np.linalg.norm(rad - d["gt"], axis=-1)[:, s3.LOWER].mean()))
        clips.append(c2)
        rng = np.random.default_rng(1000 + ci)
        for k in range(2):
            cnd = int(rng.integers(0, 3)); m = s3.blackout_mask(T, float(rng.uniform(0.1, 0.8)), rng)
            pr, po, corr = run(s3.apply_blackout(d["kp"][cnd], m), h_rf)
            tests.append({"clip": ci, "cond": cnd, "mask": np.flatnonzero(m).tolist(),
                          "ours": b64(po.astype(np.float32)), "rgb": b64(pr.astype(np.float32))})

    sdict = {k: v.float().numpy() for k, v in fus.state_dict().items() if not k.startswith("rf.")}
    W = {"inp_w": sdict["rgb.enc.inp.1.weight"].T, "inp_b": sdict["rgb.enc.inp.1.bias"]}
    for i in range(4):
        W[f"c{i}_w"] = sdict[f"rgb.enc.blocks.{i}.0.weight"].transpose(2, 1, 0); W[f"c{i}_b"] = sdict[f"rgb.enc.blocks.{i}.0.bias"]
    W["head_w"] = sdict["rgb.head.weight"][:, :, 0].T; W["head_b"] = sdict["rgb.head.bias"]
    W["mix_w"] = sdict["mix.0.weight"].transpose(2, 1, 0); W["mix_b"] = sdict["mix.0.bias"]
    W["delta_w"] = sdict["delta.weight"][:, :, 0].T; W["delta_b"] = sdict["delta.bias"]
    W["gate_w"] = sdict["gate.weight"][:, :, 0].T; W["gate_b"] = sdict["gate.bias"]
    assert {k: list(v.shape) for k, v in W.items()} == old["manifest"]

    g = e7["groups"]
    pick = lambda grp, c, m, k="mpjpe": g[grp]["mean"][c][m][k]
    about = {"src_e7": E7, "src_res": RES,
             "n_test_seq": g["cross40"]["n_seq"], "n_test_subj": g["cross40"]["n_subj"],
             "n_train_seq": json.load(open(RES))["split"]["n_seq"]["train"],
             "mean": {c: {m: pick("cross40", c, m) for m in ["RGB", "ours_mmwc", "radar_mmwc", "router_seq"]}
                      for c in ["clean", "occluded", "dark", "blackout75", "blackout100"]},
             "knee_dark": {m: pick("cross40", "dark", m, "knee_rom") for m in ["RGB", "ours_mmwc", "router_seq"]},
             "loeo_clean": {m: pick("loeo_pooled", "clean", m) for m in ["RGB", "ours_mmwc"]},
             "loeo_dark": {m: pick("loeo_pooled", "dark", m) for m in ["RGB", "ours_mmwc", "router_seq"]},
             "router_ci": {c: g["cross40"]["compare"][f"{c}|router_seq_vs_RGB|mpjpe"] for c in ["clean", "dark", "blackout75"]},
             "tau": e7["cross40"]["router_tau"]["sequence"],
             "frac_routed_test": e7["cross40"]["frac_routed_test"]}
    out = {"meta": dict(old["meta"], model=MODELS[0], radar_only_models=MODELS, n_param_live=int(sum(v.size for v in W.values())),
                        router_tau=tau, live="seed 0 (ensemble weights would exceed the 14 MB page limit)"),
           "manifest": old["manifest"], "weights": b64(np.concatenate([v.ravel() for v in W.values()]).astype(np.float16)),
           "clips": clips, "tests": tests, "about": about}
    json.dump(out, open(f"{OUT_DIR}/demo_data_final.json", "w"))
    print("tau", tau, "size MB", os.path.getsize(f"{OUT_DIR}/demo_data_final.json") / 1e6)
    for c in clips:
        print(c["seq"], {k: round(v["seq_conf"], 3) for k, v in c["presets"].items()}, round(c["radar_only_lower_mm"], 1))

if __name__ == "__main__":
    main()
