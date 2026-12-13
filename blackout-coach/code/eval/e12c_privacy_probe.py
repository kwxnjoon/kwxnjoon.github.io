import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import glob, json, os, sys
sys.dont_write_bytecode = True
from multiprocessing import Pool
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import step9_scaleup_crossenv as s9
s3, s4 = s9.s3, s9.s4
s3.OUT_DIR = s3.CACHE = "/nonexistent_guard"

OUT_DIR = os.path.join(os.environ.get("OUT_DIR", "out"), "e12_trust_modality")
CENT = os.path.join(os.environ.get("OUT_DIR", "out"), "e1_centered/cache_centered")
MODEL = os.path.join(os.environ.get("OUT_DIR", "out"), "scaleup_crossenv/models/models_s9_cross40_mmw_seed0.pt")
WIN = 10
H36M_EDGES = [(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6), (0, 7), (7, 8), (8, 9), (9, 10),
              (8, 11), (11, 12), (12, 13), (8, 14), (14, 15), (15, 16)]

def load(p):
    z = np.load(p); name = os.path.basename(p)[:-4]; zc = np.load(f"{CENT}/{name}.npz")
    gt = z["gt"]; bones = np.stack([np.linalg.norm(gt[:, a] - gt[:, b], axis=-1) for a, b in H36M_EDGES], 1)
    return dict(seq=name, env=name[:3], subj=name.split("_")[1], act=int(name.split("_")[2][1:]),
                mmw=z["mmw"], mmwc=zc["mmwc"], kp=z["kp"], kp0=z["kp"][0], bones=bones, gt=gt)

def win_feats(x):
    n = len(x) // WIN
    w = x[:n * WIN].reshape(n, WIN, -1)
    return np.concatenate([w.mean(1), w.std(1)], 1)

def fit_room(args):
    env, inp, X, y, act = args
    tr, te = act % 2 == 1, act % 2 == 0
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
    clf.fit(X[tr], y[tr])
    return env, inp, float((clf.predict(X[te]) == y[te]).mean()), int(tr.sum()), int(te.sum()), int(clf[-1].n_iter_.max())

def main():
    paths = sorted(glob.glob(f"{s9.CACHE}/E0[1-4]_S*_A*[0-9].npz")); assert len(paths) == 1080
    with Pool(32) as pool:
        data = pool.map(load, paths)

    for d in data:
        d["rf"] = [d["mmw"]]
    tr, _, _ = s9.split(data, "cross40")
    w = np.concatenate([d["mmw"] for d in tr]); mu, sd = w.mean(0), w.std(0); sd = np.where(sd < 1e-3, 1.0, sd)
    dev = "cuda"
    ck = torch.load(MODEL, map_location=dev, weights_only=False)
    fus = s4.GatedMultiRF(s3.RGBNet().to(dev), [969], 0.3).to(dev); fus.load_state_dict(ck["fusion"]); fus.eval()
    hid = {}
    fus.mix.register_forward_hook(lambda m, i, o: hid.__setitem__("h", o))
    with torch.no_grad():
        for d in data:
            rf = np.clip((d["mmw"] - mu) / sd, -10, 10).astype(np.float32)
            fus(torch.tensor(d["kp0"][None], device=dev), [torch.tensor(rf[None], device=dev)], torch.ones(1, 1, device=dev))
            d["fused"] = hid["h"][0].T.cpu().numpy()
    INPUTS = ["mmw", "mmwc", "kp0", "fused", "bones"]
    jobs = []
    for env in ["E01", "E02", "E03", "E04"]:
        D = [d for d in data if d["env"] == env]
        assert len({d["subj"] for d in D}) == 10
        for inp in INPUTS:
            F = [win_feats(d[inp]) for d in D]
            X = np.concatenate(F); y = np.concatenate([[d["subj"]] * len(f) for d, f in zip(D, F)])
            act = np.concatenate([[d["act"]] * len(f) for d, f in zip(D, F)])
            jobs.append((env, inp, X, y, act))
    with Pool(20) as pool:
        res = pool.map(fit_room, jobs)
    out = {"meta": {"window_steps": WIN, "chance": 0.1, "classifier": "StandardScaler + LogisticRegression(C=1.0, max_iter=5000)",
                    "fused_model": MODEL, "split": "train odd actions, test even actions"}, "acc": {}, "detail": {}}
    for env, inp, acc, ntr, nte, nit in res:
        out["acc"].setdefault(inp, {})[env] = acc
        out["detail"][f"{env}|{inp}"] = {"n_train_win": ntr, "n_test_win": nte, "n_iter": nit}
    for inp in INPUTS:
        out["acc"][inp]["mean"] = float(np.mean([out["acc"][inp][e] for e in ["E01", "E02", "E03", "E04"]]))
    json.dump(out, open(f"{OUT_DIR}/results/e12c_privacy_probe.json", "w"), indent=1)
    for inp in INPUTS:
        print(inp.ljust(6), {k: round(v, 3) for k, v in out["acc"][inp].items()})

if __name__ == "__main__":
    main()
