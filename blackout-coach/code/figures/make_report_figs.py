import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = os.path.join(os.environ.get("OUT_DIR", "out"), "report_assets")
R = os.path.join(os.environ.get("OUT_DIR", "out"), "e10_rf_realistic/results")
res = {s: json.load(open(f"{R}/e10b_{s}.json"))["cross40"]["results"] for s in ["orig", "aug2"]}
M = json.load(open(f"{R}/e10b_matched.json"))["matched_levels"]["matched"]

AKEYS = [("att0", 0), ("attp0p5", .5), ("attp1", 1), ("attp1p5", 1.5), ("attp2", 2), ("attp3", 3), ("attp4", 4),
         ("attp5", 5), ("attp6", 6), ("attp8", 8), ("attp10", 10)]
BKEYS = [("clean", 0), ("rf_blackout25", 25), ("rf_blackout50", 50), ("rf_blackout75", 75), ("rf_blackout100", 100)]
C = {"cam": "#52514e", "rf": "#eb6834", "orig": "#2a78d6", "aug": "#1baf7a"}

def series(keys, s, m):
    return [x for _, x in keys], [res[s][k][m]["mpjpe"] for k, _ in keys]

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3), dpi=300)
for ax, keys, xl in [(axs[0], AKEYS, "Radar attenuation (dB)"), (axs[1], BKEYS, "Radar blocked steps (%)")]:
    for lab, s, m, c, ls in [("Camera only", "orig", "rgb", C["cam"], "--"), ("Radar only", "orig", "rf", C["rf"], "-"),
                             ("Ours original", "orig", "ours", C["orig"], "-"), ("Ours RF-aug", "aug2", "ours", C["aug"], "-")]:
        x, y = series(keys, s, m)
        ax.plot(x, y, ls, color=c, lw=1.6, marker="o", ms=3, label=lab)
    ax.set_xlabel(xl)
    ax.set_ylabel("MPJPE (mm, log scale)")
    ax.set_yscale("log")
    ax.set_ylim(43, 155)
    ax.set_yticks([45, 50, 60, 80, 100, 140])
    ax.set_yticklabels(["45", "50", "60", "80", "100", "140"])
    ax.minorticks_off()
    ax.grid(axis="y", color="#e4e3df", lw=0.6)
lo, hi = min(v["A_dB"] for v in M.values()), max(v["A_dB"] for v in M.values())
axs[0].axvspan(lo, hi, color="#cfcdc6", alpha=0.5, lw=0)
axs[0].text((lo + hi) / 2, 143, "real cover range", ha="center", fontsize=7, color="#52514e")
axs[0].set_title("(a) Radar signal weakened, whole sequence", fontsize=8)
axs[1].set_title("(b) Radar missing on part of the steps", fontsize=8)
axs[1].legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/f3_rf_failure.png", dpi=300)
print("saved", f"{OUT_DIR}/f3_rf_failure.png")
