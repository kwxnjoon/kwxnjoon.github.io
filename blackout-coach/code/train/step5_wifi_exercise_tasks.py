import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import glob
import json
from multiprocessing import Pool

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn

import step3_gated_fusion as s3

OUT = s3.OUT_DIR
TRAIN_EXCL = s3.VAL_SUBJ + s3.E02_VAL + s3.TEST_SUBJ + s3.E02_TEST

class SeqClassifier(nn.Module):
    def __init__(self, d_in, n_cls=27, p_drop=0.3):
        super().__init__()
        self.enc = s3.TCN(d_in, p_drop=p_drop)
        self.head = nn.Linear(s3.HID, n_cls)

    def forward(self, x):
        return self.head(self.enc(x).mean(-1))

def run_cls(name, X, y, subj, seed, dev, epochs=150):
    tr = np.array([s not in TRAIN_EXCL for s in subj])
    va = np.array([s in s3.VAL_SUBJ + s3.E02_VAL for s in subj])
    te = np.array([s in s3.TEST_SUBJ + s3.E02_TEST for s in subj])
    mu, sd = X[tr].reshape(-1, X.shape[-1]).mean(0), X[tr].reshape(-1, X.shape[-1]).std(0)
    sd = np.where(sd < 1e-3, 1.0, sd)
    Xt = torch.tensor(np.clip((X - mu) / sd, -10, 10), dtype=torch.float32, device=dev)
    yt = torch.tensor(y, device=dev)
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = SeqClassifier(X.shape[-1]).to(dev)
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2)
    idx_tr = np.where(tr)[0]
    best, best_state = -1, None
    for ep in range(epochs):
        m.train()
        for b in np.array_split(rng.permutation(idx_tr), max(1, len(idx_tr) // 16)):
            loss = nn.functional.cross_entropy(m(Xt[b]), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
        if (ep + 1) % 10 == 0:
            m.eval()
            with torch.no_grad():
                acc = (m(Xt[va]).argmax(1) == yt[va]).float().mean().item()
            if acc > best:
                best, best_state = acc, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(best_state); m.eval()
    with torch.no_grad():
        test_acc = (m(Xt[te]).argmax(1) == yt[te]).float().mean().item()
    return best, test_acc

def dominant_period(x, fs, lo_s=1.0, hi_s=10.0):
    x = x - x.mean()
    ac = np.correlate(x, x, "full")[len(x) - 1:]
    ac = ac / (ac[0] + 1e-12)
    lo, hi = int(lo_s * fs), min(int(hi_s * fs), len(ac) - 1)
    k = lo + np.argmax(ac[lo:hi])
    return k / fs, ac[k]

def tempo_one(seq_dir):
    gt = np.load(f"{seq_dir}/ground_truth.npy")
    amp = s3.interp_nonfinite(np.concatenate(
        [sio.loadmat(f"{seq_dir}/wifi-csi/frame{i:03d}.mat")["CSIamp"] for i in range(1, 298)], -1))
    fr = amp.reshape(amp.shape[0], 297, 10).mean(-1)
    fr = (fr - fr.mean(-1, keepdims=True)) / (fr.std(-1, keepdims=True) + 1e-6)
    wifi_sig = np.abs(np.diff(fr, axis=-1)).mean(0)
    body = np.linalg.norm(np.diff(gt, axis=0), axis=-1).mean(1)
    pg, ag = dominant_period(body, 10.0)
    pw, aw = dominant_period(wifi_sig, 10.0)
    return seq_dir.replace(s3.ROOT + "/", ""), pg, ag, pw, aw

def main():
    dev = "cuda"
    caches = sorted(glob.glob(f"{s3.CACHE}/E0*.npz"))
    data = [dict(name=p.split("/")[-1][:-4], z=np.load(p)) for p in caches]
    subj = [d["name"].split("_")[1] for d in data]
    y = np.array([int(d["name"].split("_")[2][1:]) - 1 for d in data])
    inputs = {
        "WiFi": np.stack([np.concatenate([d["z"][f] for f in ["amp", "damp", "pdiff"]], -1) for d in data]),
        "mmWave": np.stack([d["z"]["mmw"] for d in data]),
        "RGB clean": np.stack([d["z"]["kp"][0] for d in data]),
        "RGB dark": np.stack([d["z"]["kp"][2] for d in data]),
    }
    res = {"n_sequences": len(data), "envs": sorted({d["name"][:3] for d in data}), "chance": 1 / 27, "recognition": {}}
    for name, X in inputs.items():
        accs = [run_cls(name, X, y, subj, seed, dev) for seed in (0, 1, 2)]
        res["recognition"][name] = {"val_acc": [a[0] for a in accs], "test_acc": [a[1] for a in accs],
                                    "test_mean": float(np.mean([a[1] for a in accs]))}
        print(f"recognition {name:10s} test acc {np.mean([a[1] for a in accs]):.3f} ± {np.std([a[1] for a in accs]):.3f}", flush=True)

    seq_dirs = [f"{s3.ROOT}/{d['name'].replace('_', '/')}" for d in data]
    with Pool(16) as pool:
        tempo = pool.map(tempo_one, seq_dirs)
    T = np.array([(t[1], t[2], t[3], t[4]) for t in tempo])
    periodic = T[:, 1] > 0.3
    rel = np.abs(T[:, 2] - T[:, 0]) / T[:, 0]
    rng = np.random.default_rng(0)
    rel_null = np.abs(rng.permutation(T[periodic, 2]) - T[periodic, 0]) / T[periodic, 0]
    res["tempo"] = {"n_periodic": int(periodic.sum()),
                    "frac_within_10pct": float((rel[periodic] < 0.1).mean()),
                    "frac_within_10pct_shuffled_null": float((rel_null < 0.1).mean()),
                    "pearson_period": float(np.corrcoef(T[periodic, 0], T[periodic, 2])[0, 1]),
                    "per_sequence": {t[0]: dict(gt_period=t[1], gt_ac=t[2], wifi_period=t[3], wifi_ac=t[4]) for t in tempo}}
    print(f"tempo: periodic {periodic.sum()}, WiFi period within 10% of GT {res['tempo']['frac_within_10pct']:.3f} "
          f"(shuffled null {res['tempo']['frac_within_10pct_shuffled_null']:.3f}), r = {res['tempo']['pearson_period']:.3f}", flush=True)
    json.dump(res, open(f"{OUT}/results_s5_wifi_exercise_tasks.json", "w"), indent=1, default=float)

if __name__ == "__main__":
    main()
