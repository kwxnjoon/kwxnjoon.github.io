import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import json, os, sys
sys.dont_write_bytecode = True
import numpy as np
import step13b_stats as st
st.OUT_DIR = "/nonexistent_guard"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = os.path.join(os.environ.get("OUT_DIR", "out"), "e8_rf_occlusion")
PROTOS = ["cross40"] + [f"loeo_E0{k}" for k in range(1, 5)]

def load(name):
    return dict(np.load(f"{OUT_DIR}/results/e8b_{name}.npz"))

def main():
    Z = {P: load(f"orig_{P}") for P in PROTOS}
    Z["loeo_pooled"] = {k: np.concatenate([Z[P][k] for P in PROTOS[1:]]) for k in Z["loeo_E01"]}
    conds = sorted({k.split("|")[1] for k in Z["cross40"] if k.startswith("mpjpe|")})
    out = {"meta": {"diff": "b - a, negative = b better", "bootstrap": "subject cluster 10000 seed 0 (step13b)"}}
    for P in ["cross40", "loeo_pooled"] + PROTOS[1:]:
        z = Z[P]; s = z["subj"]; r = {}
        for c in conds:
            for met in ("mpjpe", "lower"):
                r[f"{c} | {met} | ours vs RGB"] = st.compare(z[f"{met}|{c}|rgb"], z[f"{met}|{c}|ours"], s)
                r[f"{c} | {met} | ours vs RF only"] = st.compare(z[f"{met}|{c}|rf"], z[f"{met}|{c}|ours"], s)
        out[f"orig|{P}"] = r
    aug = os.path.exists(f"{OUT_DIR}/results/e8b_aug_cross40.npz")
    if aug:
        A = load("aug_cross40"); O = Z["cross40"]; s = O["subj"]; assert (A["seq"] == O["seq"]).all()
        r = {}
        for c in conds:
            for met in ("mpjpe", "lower"):
                r[f"{c} | {met} | aug vs orig ours"] = st.compare(O[f"{met}|{c}|ours"], A[f"{met}|{c}|ours"], s)
                r[f"{c} | {met} | aug ours vs RGB"] = st.compare(A[f"{met}|{c}|rgb"], A[f"{met}|{c}|ours"], s)
        out["aug|cross40"] = r
    json.dump(out, open(f"{OUT_DIR}/results/e8d_stats.json", "w"), indent=1)

    z = Z["cross40"]; s = z["subj"]
    fr = [0, 25, 50, 75, 100]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    series = [("RGB only", "rgb", z, "#52514e", "o"), ("RF only", "rf", z, "#eb6834", "s"),
              ("Ours (original)", "ours", z, "#2a78d6", "D")]
    if aug:
        series.append(("Ours (RF-aug retrained)", "ours", A, "#1baf7a", "^"))
    for ax, fam, title in [(axes[0], "rf_blackout", "RF temporal blackout"), (axes[1], "rf_lower_del", "RF lower-body point deletion")]:
        keys = ["clean"] + [f"{fam}{f}" for f in fr[1:]]
        for lab, m, src, col, mk in series:
            y = [src[f"mpjpe|{k}|{m}"].mean() for k in keys]
            ci = np.array([st.boot_ci_subj(src[f"mpjpe|{k}|{m}"], s) for k in keys])
            ax.plot(fr, y, color=col, marker=mk, lw=2, ms=6, label=lab)
            ax.fill_between(fr, ci[:, 0], ci[:, 1], color=col, alpha=0.15, lw=0)
        ax.set_title(title, fontsize=10); ax.set_xlabel("RF-occluded steps (%)"); ax.set_xticks(fr)
        ax.grid(alpha=0.25); ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("MPJPE (mm), cross40 test")
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Clean camera, RF occluded. Band = subject bootstrap 95% CI", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/fig_mpjpe_vs_rf_occlusion.png", dpi=300)
    print("saved; aug included:", aug)

if __name__ == "__main__":
    main()
