import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import glob
import json
from multiprocessing import Pool

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
from scipy.signal import stft, find_peaks

import step3_gated_fusion as s3

ROOT = s3.ROOT
OUT = s3.OUT_DIR
VAL = ["S08", "S18", "S28", "S38"]
TEST = ["S09", "S10", "S19", "S20", "S29", "S30", "S39", "S40"]
K_PC, NPERSEG, HOP = 3, 32, 10
AC_MIN = 0.3
DUR_S = 29.7

def pca_first(x, k):

    u, s, vt = np.linalg.svd(x - x.mean(1, keepdims=True), full_matrices=False)
    return vt[:k] * s[:k, None]

def first_peak_period(sig, fs, lo_s=1.0, hi_s=10.0):
    sig = sig - sig.mean()
    ac = np.correlate(sig, sig, "full")[len(sig) - 1:]
    ac = ac / (ac[0] + 1e-12)
    lo, hi = int(lo_s * fs), min(int(hi_s * fs), len(ac) - 1)
    peaks, _ = find_peaks(ac[lo:hi], height=AC_MIN)
    if len(peaks) == 0:
        return np.nan, float(ac[lo:hi].max())
    k = lo + peaks[0]
    return k / fs, float(ac[k])

def global_max_period(sig, fs, lo_s=1.0, hi_s=10.0):
    sig = sig - sig.mean()
    ac = np.correlate(sig, sig, "full")[len(sig) - 1:]
    ac = ac / (ac[0] + 1e-12)
    lo, hi = int(lo_s * fs), min(int(hi_s * fs), len(ac) - 1)
    k = lo + np.argmax(ac[lo:hi])
    return k / fs, float(ac[k])

def process(seq_dir):
    name = seq_dir.replace(ROOT + "/", "").replace("/", "_")
    gt = np.load(f"{seq_dir}/ground_truth.npy")
    amp = s3.interp_nonfinite(np.concatenate(
        [sio.loadmat(f"{seq_dir}/wifi-csi/frame{i:03d}.mat")["CSIamp"] for i in range(1, 298)], -1))
    amp = s3.zscore_t(amp).reshape(3, 114, -1)
    pcs = np.concatenate([pca_first(amp[a], K_PC) for a in range(3)])
    _, _, Z = stft(pcs, fs=100.0, nperseg=NPERSEG, noverlap=NPERSEG - HOP, boundary=None, padded=False)
    spec = np.log1p(np.abs(Z))
    n_win = spec.shape[-1]
    frame_spec = np.zeros((9, spec.shape[1], 297), np.float32)
    frame_spec[..., :min(297, n_win)] = spec[..., :297]
    steps = range(0, 297, 3)
    doppler = np.stack([frame_spec[..., f:f + 3].mean(-1).ravel() for f in steps])

    fr = amp.reshape(342, 297, 10)
    old = np.stack([np.concatenate([fr[:, f:f + 3].mean((1, 2)),
                                    np.abs(np.diff(fr[:, f:f + 3].reshape(342, -1), axis=-1)).mean(-1)]) for f in steps])

    wifi_old = np.abs(np.diff(amp.reshape(342, 297, 10).mean(-1), axis=-1)).mean(0)
    body_old = np.linalg.norm(np.diff(gt, axis=0), axis=-1).mean(1)
    root_rel = (gt - gt[:, :1]).reshape(297, -1)
    gt_pc = pca_first(root_rel.T, 1)[0]
    wifi_pc = np.stack([pca_first(amp[a].reshape(114, 297, 10).mean(-1), 1)[0] for a in range(3)])
    wifi_pc = wifi_pc[np.argmax(wifi_pc.std(1))]
    t = {"old": (global_max_period(body_old, 10.0), global_max_period(wifi_old, 10.0)),
         "new": (first_peak_period(gt_pc, 10.0), first_peak_period(wifi_pc, 10.0))}
    return dict(name=name, doppler=doppler.astype(np.float32), old=old.astype(np.float32), tempo=t)

class SeqClassifier(nn.Module):
    def __init__(self, d_in, n_cls=27):
        super().__init__()
        self.enc = s3.TCN(d_in, p_drop=0.3)
        self.head = nn.Linear(s3.HID, n_cls)

    def forward(self, x):
        return self.head(self.enc(x).mean(-1))

def classify(X, y, subj, seed, dev, epochs=150):
    tr = np.array([s not in VAL + TEST for s in subj]); va = np.isin(subj, VAL); te = np.isin(subj, TEST)
    flat = X[tr].reshape(-1, X.shape[-1])
    mu, sd = flat.mean(0), flat.std(0); sd = np.where(sd < 1e-3, 1.0, sd)
    Xt = torch.tensor(np.clip((X - mu) / sd, -10, 10), dtype=torch.float32, device=dev)
    yt = torch.tensor(y, device=dev)
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = SeqClassifier(X.shape[-1]).to(dev)
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2)
    idx = np.where(tr)[0]; best, state = -1, None
    for ep in range(epochs):
        m.train()
        for b in np.array_split(rng.permutation(idx), max(1, len(idx) // 16)):
            loss = nn.functional.cross_entropy(m(Xt[b]), yt[b]); opt.zero_grad(); loss.backward(); opt.step()
        if (ep + 1) % 10 == 0:
            m.eval()
            with torch.no_grad():
                a = (m(Xt[va]).argmax(1) == yt[va]).float().mean().item()
            if a > best:
                best, state = a, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(state); m.eval()
    with torch.no_grad():
        return best, (m(Xt[te]).argmax(1) == yt[te]).float().mean().item()

def tempo_metrics(T, key):
    ref = np.array([t[key][0][0] for t in T]); ref_ac = np.array([t[key][0][1] for t in T])
    wif = np.array([t[key][1][0] for t in T])
    periodic = np.isfinite(ref) & (ref_ac > AC_MIN)
    r, w = ref[periodic], wif[periodic]
    ok = np.isfinite(w)
    within = np.zeros(len(r), bool); within[ok] = np.abs(w[ok] - r[ok]) / r[ok] < 0.1
    cnt_err = np.where(ok, np.abs(DUR_S / np.where(ok, w, 1) - DUR_S / r), np.nan)
    rng = np.random.default_rng(0); perm = rng.permutation(len(w))
    wn = w[perm]; okn = np.isfinite(wn)
    within_null = np.zeros(len(r), bool); within_null[okn] = np.abs(wn[okn] - r[okn]) / r[okn] < 0.1
    return {"n_periodic": int(periodic.sum()), "wifi_detected_frac": float(ok.mean()),
            "within_10pct": float(within.mean()), "within_10pct_null": float(within_null.mean()),
            "rep_count_abs_err_median": float(np.nanmedian(cnt_err)),
            "ref_rep_count_median": float(np.median(DUR_S / r))}

def main():
    seqs = sorted(glob.glob(f"{ROOT}/E0[1-4]/S*/A*"))
    with Pool(16) as pool:
        res = pool.map(process, seqs, chunksize=4)
    subj = np.array([r["name"].split("_")[1] for r in res])
    y = np.array([int(r["name"].split("_")[2][1:]) - 1 for r in res])
    D = np.stack([r["doppler"] for r in res]); O = np.stack([r["old"] for r in res])
    out = {"n_sequences": len(res), "chance": 1 / 27, "recognition": {}}
    dev = "cuda"
    for name, X in [("old features", O), ("Doppler (PCA+STFT)", D), ("old + Doppler", np.concatenate([O, D], -1))]:
        accs = [classify(X, y, subj, s, dev) for s in (0, 1, 2)]
        out["recognition"][name] = {"test_mean": float(np.mean([a[1] for a in accs])),
                                    "test_std": float(np.std([a[1] for a in accs])),
                                    "val": [a[0] for a in accs], "test": [a[1] for a in accs]}
        print(f"recognition {name:20s} test acc {out['recognition'][name]['test_mean']:.3f} ± {out['recognition'][name]['test_std']:.3f}", flush=True)
    T = [r["tempo"] for r in res]
    out["tempo"] = {"old (unsigned speed, global max)": tempo_metrics(T, "old"),
                    "new (signed PCA, first peak)": tempo_metrics(T, "new")}
    for k, v in out["tempo"].items():
        print(f"tempo {k}: {v}", flush=True)
    json.dump(out, open(f"{OUT}/results_s6_wifi_signal_processing.json", "w"), indent=1, default=float)

if __name__ == "__main__":
    main()
