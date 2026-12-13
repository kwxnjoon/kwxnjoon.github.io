import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import json, os, sys
sys.dont_write_bytecode = True
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.text as mtext
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch
from PIL import Image

OUT_DIR = os.path.join(os.environ.get("OUT_DIR", "out"), "report_assets/neurips_figs")
QD = os.path.join(os.environ.get("OUT_DIR", "out"), "final_qualitative")
EXP = os.path.join(os.environ.get("OUT_DIR", "out"), "")
E10 = os.path.join(os.environ.get("OUT_DIR", "out"), "e10_rf_realistic/results")
import qual_common as Q
import step6_wifi_signal_processing as s6
import step7_per_rep_coaching as s7

TW = 5.5
MIN_PT = 6.0
FORBID = (":", ";", "—")
HERO = "E03_S29_A10"

C = dict(gt="#000000", cam="#E69F00", ours="#0072B2", rad="#009E73", wifi="#CC79A7", aug="#D55E00",
         base="#a9a9a9", wrong="#5c5c5c", block="#e4e4e4", ink="#222222", muted="#5a5a5a")
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 1.5, "axes.titlepad": 3,
    "lines.linewidth": 1.2, "legend.handlelength": 1.6, "legend.columnspacing": 1.0, "legend.handletextpad": 0.4,
    "savefig.dpi": 300})
_F = {}

def fwd():
    if "f" not in _F:
        _F["f"] = np.load(f"{QD}/forward_cross40.npz")
    return _F["f"]

def save(fig, name):
    path = f"{OUT_DIR}/{name}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    w, h = Image.open(path).size
    win = w / 300.0
    texts = [t for t in fig.findobj(mtext.Text) if t.get_visible() and t.get_text().strip()]
    bad = [t.get_text() for t in texts if any(c in t.get_text() for c in FORBID)]
    assert not bad, f"{name} forbidden characters in {bad}"
    fmin = min(t.get_fontsize() for t in texts) * TW / win
    plt.close(fig)
    print(f"{name}.png  {w}x{h} px  {win:.2f} x {h / 300:.2f} in  aspect {w / h:.2f}  min font at 5.5 in {fmin:.1f} pt"
          + ("" if fmin >= MIN_PT - 0.05 else "  WARNING small font"))
    return path

def tag(ax, s, x=-0.02, y=1.0, **kw):
    ax.text(x, y, s, transform=ax.transAxes, ha="left", va="bottom", fontsize=7, **kw)

def spans(ax, ts, mask, step=0.3, **kw):
    for a, b in zip(*[np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]) == q) for q in (1, -1)]):
        ax.axvspan(ts[a], ts[b - 1] + step, lw=0, **kw)

def off(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

def skel(ax, P, view="front", lw=1.0):
    Q.draw_skel(ax, P[0], C["gt"], view, lw=lw * 1.25)
    Q.draw_skel(ax, P[1], C["cam"], view, lw=lw)
    Q.draw_skel(ax, P[2], C["ours"], view, ls=(0, (2.5, 1.2)), lw=lw)
    Q.clean_ax(ax)

def pose_legend(extra=(), ours_ls=(0, (2.5, 1.2))):
    h = [Line2D([], [], color=C["gt"], lw=1.4), Line2D([], [], color=C["cam"], lw=1.2),
         Line2D([], [], color=C["ours"], lw=1.2, ls=ours_ls)] + [e[0] for e in extra]
    return h, ["Ground truth", "Camera only", "Ours (camera + radar)"] + [e[1] for e in extra]

def blocked_img(ax, w=400, text="blocked"):
    ax.imshow(np.zeros((480, w, 3))); off(ax)
    ax.text(0.5, 0.5, text, color="w", ha="center", va="center", fontsize=6.5, transform=ax.transAxes)

def box(ax, x, y, w, h, lines, ec, fc, fs=6.5):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.035",
                                ec=ec, fc=fc, lw=0.9))
    ax.text(x, y, lines, ha="center", va="center", fontsize=fs, color=C["ink"], linespacing=1.15)

def arrow(ax, p0, p1, color="#444444", label=None, lx=0, ly=0.045, rad=0.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=6, lw=0.8, color=color,
                                 shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))
    if label:
        ax.text((p0[0] + p1[0]) / 2 + lx, (p0[1] + p1[1]) / 2 + ly, label, ha="center", va="bottom", fontsize=6.5,
                color=C["ink"])

def tint(hexc, a=0.13):
    rgb = np.array(matplotlib.colors.to_rgb(hexc))
    return tuple(1 - a * (1 - rgb))

def f1():
    import scipy.io as sio
    SD = f"{Q.ROOT}/{HERO.replace('_', '/')}"
    sel = json.load(open(f"{QD}/selected_examples.json"))["sensor_figure"]
    tc, fc, fb = sel["clean_step"], sel["clean_frame"], sel["blocked_frame"]
    kp = np.load(f"{Q.N}/cache/{HERO}.npz")["kp"].reshape(3, 99, 17, 3)
    F = fwd(); h = list(F["seq"]).index(HERO); mask = F["masks_blackout75"][h]
    H = 2.75
    fig = plt.figure(figsize=(TW, H))
    top = fig.add_gridspec(1, 5, left=0.025, right=0.995, top=0.90, bottom=0.555,
                           width_ratios=[0.6, 0.6, 0.6, 0.78, 2.45], wspace=0.22)
    img = Q.load_frame(HERO, fc) / 255.0
    for j, (ci, name) in enumerate([(0, "clean"), (2, "dark")]):
        ax = fig.add_subplot(top[0, j])
        ax.imshow(img if ci == 0 else Q.degrade_dark(img * 255.0, tc))
        k = kp[ci, tc]; px, py = (k[:, 0] + 0.5) * 640, (k[:, 1] + 0.5) * 480
        for a, b in Q.COCO_BONES:
            ax.plot(px[[a, b]], py[[a, b]], color=C["cam"], lw=0.7)
        ax.scatter(px, py, s=1.5, color=C["cam"], zorder=3, lw=0)
        ax.set_xlim(120, 520); ax.set_ylim(480, 0); off(ax)
        ax.set_title(f"Camera, {name}\nconfidence {k[:, 2].mean():.2f}", fontsize=6.5)
        if j == 0:
            tag(ax, "(a)", x=0.0, y=1.32)
    ax = fig.add_subplot(top[0, 2]); blocked_img(ax); ax.set_title("Camera, blocked\n ", fontsize=6.5)
    ax = fig.add_subplot(top[0, 3])
    p = np.concatenate([np.fromfile(f"{SD}/mmwave/frame{i:03d}.bin", dtype=np.float64).reshape(-1, 5)
                        for i in range(fb, fb + 3)])
    (d0, d1), (l0, l1), (v0, v1) = Q.s3.MMW_RANGE
    for x in np.linspace(l0, l1, Q.s3.MMW_BINS[1] + 1):
        ax.axvline(x, color="0.88", lw=0.35, zorder=0)
    for y in np.linspace(v0, v1, Q.s3.MMW_BINS[2] + 1):
        ax.axhline(y, color="0.88", lw=0.35, zorder=0)
    ax.scatter(p[:, 1], p[:, 2], s=2.5, color=C["rad"], lw=0)
    ax.set_xlim(l0, l1); ax.set_ylim(v0, v1); ax.set_aspect("equal")
    ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1]); ax.set_xlabel("lateral (m)", labelpad=0.5)
    ax.set_title(f"Radar, same step\n{len(p)} points", fontsize=6.5)
    amp = Q.s3.interp_nonfinite(np.concatenate([sio.loadmat(f"{SD}/wifi-csi/frame{i:03d}.mat")["CSIamp"]
                                                for i in range(1, 298)], -1))
    amp = Q.s3.zscore_t(amp).reshape(3, 114, 297, 10).mean(-1)
    pcs = np.stack([s6.pca_first(amp[a], 1)[0] for a in range(3)]); pc = pcs[int(np.argmax(pcs.std(1)))]
    _, wpk, gpk, _ = s7.wifi_and_gt_reps(SD)
    t = np.arange(297) / 10
    ax = fig.add_subplot(top[0, 4])
    spans(ax, (Q.FRAMES - 1) / 10, mask, color=C["block"])
    for g in gpk:
        ax.axvline(t[g], color=C["gt"], lw=0.6, ls=(0, (1, 1.2)))
    ax.plot(t, pc, color=C["wifi"], lw=0.8)
    ax.plot(t[wpk], pc[wpk] + 0.25 * pc.std(), "v", color=C["wifi"], ms=3.2, mec="w", mew=0.3)
    ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlim(0, 29.7)
    ax.set_xlabel("time (s)", labelpad=0.5)
    ax.set_title("WiFi CSI, first principal component", fontsize=6.5, pad=11)
    ax.legend([Line2D([], [], color=C["wifi"], marker="v", ls="", ms=3.2), Line2D([], [], color=C["gt"], lw=0.6, ls=(0, (1, 1.2))),
               Patch(color=C["block"])], [f"WiFi peak ({len(wpk)})", f"true repetition ({len(gpk)})", "camera blocked"],
              loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=3, frameon=False, fontsize=6, borderaxespad=0,
              handlelength=1.2, columnspacing=0.8)

    DH = 1.30
    ax = fig.add_axes([0.0, 0.0, 1.0, DH / H]); ax.set_xlim(0, TW); ax.set_ylim(0, DH); off(ax)
    tag(ax, "(b)", x=0.0, y=0.93)
    yc, yr, yw, bh = 0.98, 0.56, 0.16, 0.27
    xs, ws = [0.42, 1.43, 2.58], [0.74, 0.98, 1.0]
    rows = [(yc, C["cam"], ["RGB camera", "Keypoint R-CNN\n2D keypoints", "Camera TCN\n(frozen)"]),
            (yr, C["rad"], ["60 GHz mmWave\nradar", "Point histograms\n969-d per step", "Radar encoder\nand mix net"]),
            (yw, C["wifi"], ["WiFi CSI", "First component\nand peaks", "Repetition\nwindows"])]
    for y, col, labs in rows:
        for i, (x, w, lab) in enumerate(zip(xs, ws, labs)):
            box(ax, x, y, w, bh, lab, col, (0.93, 0.93, 0.93) if "frozen" in lab else tint(col))
        for i in range(2):
            arrow(ax, (xs[i] + ws[i] / 2, y), (xs[i + 1] - ws[i + 1] / 2, y))
    arrow(ax, (xs[2], yc - bh / 2), (xs[2], yr + bh / 2))
    ax.text(xs[2] + 0.04, (yc + yr) / 2, "camera features", ha="left", va="center", fontsize=6, color=C["muted"])
    fx, fw, fh = 4.62, 1.62, 0.70
    fy = (yc + yr) / 2
    box(ax, fx, fy, fw, fh, "", C["ours"], tint(C["ours"], 0.16))
    ax.text(fx, fy + 0.13, "Final 3D pose", ha="center", va="center", fontsize=7, color=C["ink"], weight="bold")
    ax.text(fx, fy - 0.09, r"$\hat{P} = P_{\mathrm{cam}} + \sigma(g)\,\delta$", ha="center", va="center", fontsize=7.5,
            color=C["ink"])
    x0, x1 = xs[2] + ws[2] / 2, fx - fw / 2
    arrow(ax, (x0, yc), (x1, yc), label=r"$P_{\mathrm{cam}}$", ly=0.02)
    arrow(ax, (x0, yr), (x1, yr), label=r"$\delta$ and gate $g$", ly=0.02)
    box(ax, fx, yw, fw, bh, "Per-repetition knee ROM\nfor coaching", C["ours"], tint(C["ours"], 0.16))
    arrow(ax, (fx, fy - fh / 2), (fx, yw + bh / 2))
    arrow(ax, (x0, yw), (x1, yw))
    return save(fig, "f1_teaser_system")

CASES = [("E04_S39_A26", "blackout75", 94), ("E01_S09_A26", "dark", 100), ("E01_S10_A27", "dark", 244)]

def axin(fig, x, ytop, w, h, anchor="C"):
    W, H = fig.get_size_inches()
    ax = fig.add_axes([x / W, 1 - (ytop + h) / H, w / W, h / H]); ax.set_anchor(anchor)
    return ax

def ftext(fig, x, ytop, s, **kw):
    W, H = fig.get_size_inches()
    kw.setdefault("fontsize", 7); kw.setdefault("va", "top")
    fig.text(x / W, 1 - ytop / H, s, **kw)

def dark_tile(ax, img, inset=(0.5, 0.0, 0.5, 0.42)):
    ax.imshow(img); off(ax)
    ia = ax.inset_axes(list(inset)); ia.imshow(np.clip(img * 10, 0, 1)); off(ia)
    for sp in ia.spines.values():
        sp.set_visible(True); sp.set_color("w"); sp.set_linewidth(0.5)
    ia.text(0.06, 0.94, "x10", transform=ia.transAxes, color="w", fontsize=6, va="top")

def draw_cases(fig, y0):
    F = fwd(); P = np.load(f"{Q.N}/results/preds_s9_cross40_mmw.npz"); seqs = list(F["seq"])
    out = {}
    ih, iw = 1.03, 0.6
    for j, (seq, cond, f) in enumerate(CASES):
        k = seqs.index(seq); t = int(np.where(Q.FRAMES == f)[0][0]); x0 = 0.02 + j * 1.85
        a0 = axin(fig, x0, y0 + 0.24, iw, ih)
        if cond == "dark":
            dark_tile(a0, Q.degrade_dark(Q.load_frame(seq, f), t)[:, 180:460])
        else:
            assert F[f"masks_{cond}"][k][t]
            blocked_img(a0, 280)
        g, pr, po = P["gt"][k][t], P[f"RGB|{cond}"][k][t], P[f"RGB+RF|{cond}"][k][t]
        er, eo = [1000 * np.linalg.norm(x - g, axis=-1).mean() for x in (pr, po)]
        a1 = axin(fig, x0 + iw + 0.05, y0 + 0.24, 0.72, ih, "S"); a2 = axin(fig, x0 + iw + 0.8, y0 + 0.24, 0.36, ih, "S")
        skel(a1, (g, pr, po), "front"); skel(a2, (g, pr, po), "side")
        ftext(fig, x0 + iw / 2, y0, f"{seq.split('_')[1]}, {'dark' if cond == 'dark' else 'blocked'}\nmodel input",
              fontsize=6.5, ha="center")
        ftext(fig, x0 + iw + 0.41, y0, f"Camera {er:.0f} mm\nOurs {eo:.0f} mm", fontsize=6.5, ha="center")
        ftext(fig, x0 + iw + 0.98, y0 + 0.11, "side", fontsize=6.5, ha="center")
        out[seq] = (float(er), float(eo))
    return out

def strip_data():
    F = fwd(); h = list(F["seq"]).index(HERO); mask = F["masks_blackout75"][h]
    fr = np.arange(1, 298)
    interp = lambda P: np.stack([np.interp(fr, Q.FRAMES, P[:, j, c]) for j in range(17) for c in range(3)], -1).reshape(-1, 17, 3)
    GT, PR, PO = [interp(x[h].astype(np.float32)) for x in (F["gt"], F["rgb_s0_blackout75"], F["ours_s0_blackout75"])]
    blocked = mask[np.minimum((fr - 1) // 3, 98)]
    pick = np.linspace(0, len(fr) - 1, 6).round().astype(int)
    err = {k: 1000 * np.linalg.norm(P - GT, axis=-1).mean(-1) for k, P in [("cam", PR), ("ours", PO)]}
    return fr, GT, PR, PO, blocked, pick, err

def draw_strip(fig, y0):
    fr, GT, PR, PO, blocked, pick, err = strip_data()
    for j, i in enumerate(pick):
        x0 = 0.02 + j * 0.915
        ax = axin(fig, x0, y0 + 0.14, 0.44, 0.66, "S")
        if blocked[i]:
            blocked_img(ax)
        else:
            ax.imshow(Q.load_frame(HERO, fr[i])[:, 120:520]); off(ax)
        ax = axin(fig, x0 + 0.44, y0 + 0.14, 0.44, 0.66, "S")
        skel(ax, (GT[i], PR[i], PO[i]), "front", lw=0.9); ax.set_xlim(-0.6, 0.6); ax.set_ylim(-1.1, 0.8)
        ftext(fig, x0 + 0.44, y0, f"t = {(fr[i] - 1) / 10:.1f} s", fontsize=6.5, ha="center")
        ftext(fig, x0 + 0.44, y0 + 0.84, f"camera {err['cam'][i]:.0f}, ours {err['ours'][i]:.0f}", fontsize=6, ha="center")
    return {"t_s": [float((fr[i] - 1) / 10) for i in pick], "blocked": [bool(blocked[i]) for i in pick],
            "cam_mm": [float(err["cam"][i]) for i in pick], "ours_mm": [float(err["ours"][i]) for i in pick]}

def f2():
    h, l = pose_legend()
    fig = plt.figure(figsize=(TW, 2.8))
    ftext(fig, 0.0, 0.0, "(a) Hand-picked hard cases, model input and 3D pose")
    a = draw_cases(fig, 0.17)
    ftext(fig, 0.0, 1.5, "(b) One session under 75% blackout, six evenly spaced frames, MPJPE in mm")
    b = draw_strip(fig, 1.67)
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01), fontsize=6.5)
    save(fig, "f2_qualitative_pose")
    for name, fn, hh in [("f2a_hard_cases", draw_cases, 1.47), ("f2b_filmstrip", draw_strip, 1.24)]:
        fig = plt.figure(figsize=(TW, hh)); fn(fig, 0.0)
        fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02), fontsize=6.5)
        save(fig, name)
    print("F2 numbers", json.dumps({"cases": a, "strip": b}))

def f3():
    r = json.load(open(f"{EXP}/e6_harness/results/e6_results.json"))["cross40"]
    fig = plt.figure(figsize=(TW, 2.05))
    ax = fig.add_axes([0.075, 0.17, 0.30, 0.69])
    pos = [[0.585, 0.17, 0.19, 0.69], [0.80, 0.17, 0.19, 0.69]]
    dc = r["degradation_curve"]; lv = sorted(dc, key=float)
    x = [dc[k]["actual_blocked_frac"] * 100 for k in lv]
    ycam, yours = [dc[k]["RGB"] for k in lv], [dc[k]["ours"] for k in lv]
    ax.plot(x, ycam, "-o", color=C["cam"], ms=2.8, lw=1.2, mec="w", mew=0.4)
    ax.plot(x, yours, "-o", color=C["ours"], ms=2.8, lw=1.2, mec="w", mew=0.4)
    ax.axhline(r["radar_only_mpjpe"], color=C["rad"], lw=1.1, ls=(0, (3, 1.5)))
    ax.text(88, 108, "Camera only", color=C["ink"], fontsize=6.5, ha="right", va="center")
    ax.text(60, 47.5, "Ours", fontsize=6.5, ha="center", va="top", color=C["ink"])
    ax.text(2, r["radar_only_mpjpe"] + 1.5, "Radar only", fontsize=6.5, va="bottom", color=C["ink"])
    ax.set_xlabel("camera steps blocked (%)"); ax.set_ylabel("MPJPE (mm)")
    ax.set_xlim(-3, 103); ax.set_ylim(40, 118); ax.set_xticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", color="#ececec", lw=0.5); ax.set_axisbelow(True)
    ax.set_title("(a) Camera blackout sweep", loc="left", x=-0.2)

    bl, sh = r["baselines_mpjpe"], r["shuffle_mpjpe"]
    rows = [("Camera only", lambda c: bl[c]["RGB"], C["cam"]),
            ("2D keypoint interp.", lambda c: bl[c]["interp2d_kp+RGB"], C["base"]),
            ("3D pose interp.", lambda c: bl[c]["interp3d_RGBpred"], C["base"]),
            ("Hard switch to radar", lambda c: bl[c]["hard_switch"], C["base"]),
            ("Average of both", lambda c: bl[c]["average_RGB_radar"], C["base"]),
            ("Radar only", lambda c: bl[c]["radar_only"], C["rad"]),
            None,
            ("shifted 49 steps", lambda c: sh[c]["time_shift49"], C["wrong"]),
            ("other person", lambda c: sh[c]["partner_subject"], C["wrong"]),
            ("other action", lambda c: sh[c]["next_action"], C["wrong"]),
            ("all zero", lambda c: sh[c]["zero"], C["wrong"]),
            ("Ours", lambda c: bl[c]["ours"], C["ours"])]
    assert all(abs(bl[c]["ours"] - sh[c]["own"]) < 1e-6 for c in ("dark", "blackout75"))
    ys = np.arange(len(rows))
    for j, (cond, title) in enumerate([("dark", "(b) Dark camera"), ("blackout75", "(c) Blackout 75%")]):
        ax = fig.add_axes(pos[j])
        for y, row in zip(ys, rows):
            if row is None:
                continue
            v = row[1](cond)
            ax.barh(y, v, height=0.68, color=row[2], lw=0)
            ax.text(v + 2, y, f"{v:.1f}", va="center", fontsize=6, color=C["ink"])
        ax.set_ylim(len(rows) - 0.4, -0.6); ax.set_xlim(0, 165); ax.set_xticks([0, 50, 100, 150])
        ax.set_xlabel("MPJPE (mm)"); ax.set_title(title, loc="left")
        ax.axhline(6, color="#bbbbbb", lw=0.5)
        ax.tick_params(axis="y", length=0)
        if j == 0:
            ax.set_yticks([y for y, row in zip(ys, rows) if row is not None])
            ax.set_yticklabels([row[0] for row in rows if row is not None])
            ax.text(-0.03, 6, "Ours with wrong radar", transform=ax.get_yaxis_transform(), ha="right", va="center",
                    fontsize=6.5, style="italic", color=C["muted"])
            for tl in ax.get_yticklabels():
                if tl.get_text() in ("shifted 49 steps", "other person", "other action", "all zero"):
                    tl.set_color(C["muted"])
        else:
            ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    return save(fig, "f3_camera_failure_quant")

def f4():
    F = fwd(); h = list(F["seq"]).index(HERO); mask = F["masks_blackout75"][h]
    n1 = json.load(open(f"{QD}/fig1_numbers.json")); leg = n1["leg_index"]
    t_s = (Q.FRAMES - 1) / 10
    fig = plt.figure(figsize=(TW, 2.75))
    gtop = fig.add_gridspec(1, 2, width_ratios=[2.15, 1.0], wspace=0.2, left=0.075, right=0.995, top=0.86, bottom=0.555)
    ax = fig.add_subplot(gtop[0])
    spans(ax, t_s, mask, color=C["block"])
    P = {"gt": F["gt"][h], "cam": F["rgb_s0_blackout75"][h], "rad": F["rf_s0"][h], "ours": F["ours_s0_blackout75"][h]}
    for k, ls, lw in [("gt", "-", 1.1), ("cam", "-", 1.0), ("rad", (0, (1, 1)), 0.9), ("ours", "-", 1.0)]:
        ax.plot(t_s, Q.knee_angles(P[k].astype(np.float32))[:, leg], color=C[k], ls=ls, lw=lw)
    for s in n1["wifi_rep_steps"]:
        ax.plot([t_s[s]] * 2, [93, 99], color=C["wifi"], lw=1.3, solid_capstyle="butt")
    ax.set_ylim(92, 186); ax.set_xlim(0, 29.7)
    ax.set_xlabel("time (s)"); ax.set_ylabel(f"{['right', 'left'][leg]} knee angle (°)")
    ax.set_title("(a) Knee angle, camera blocked on 75% of steps", loc="left")
    ax = fig.add_subplot(gtop[1])
    rom = n1["blackout75_per_rep_rom_deg"]; x = np.arange(1, len(rom["GT"]) + 1)
    for k, kk, ls in [("GT", "gt", "-"), ("RGB", "cam", "-"), ("radar", "rad", (0, (1, 1))), ("ours", "ours", "-")]:
        ax.plot(x, rom[k], color=C[kk], ls=ls, lw=1.0, marker="o", ms=2.4, mec="w", mew=0.3)
    ax.set_xticks([1, 4, 8, 12]); ax.set_xlim(0.5, 12.5); ax.set_ylim(0, 82)
    ax.set_xlabel("WiFi repetition"); ax.set_ylabel("knee ROM (°)")
    ax.set_title("(b) Knee ROM per repetition", loc="left")
    h_, l_ = pose_legend(ours_ls="-", extra=[(Line2D([], [], color=C["rad"], lw=0.9, ls=(0, (1, 1))), "Radar only"),
                          (Patch(color=C["block"]), "camera blocked"),
                          (Line2D([], [], color=C["wifi"], lw=1.3), "WiFi repetition start")])
    l_[2] = "Ours"
    fig.legend(h_, l_, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.905), fontsize=6.2,
               columnspacing=0.8, handlelength=1.4)

    nb = json.load(open(f"{QD}/fig10_bones_numbers.json"))
    im = np.asarray(Image.open(f"{QD}/fig10_skel_skin_bones.png").convert("RGB"))
    cols = [(194, 464), (543, 812), (890, 1170), (1239, 1519), (1584, 1873), (1934, 2221)]
    g2 = fig.add_gridspec(1, 3, left=0.0, right=1.0, top=0.375, bottom=0.0, wspace=0.12)
    labs = [("gt", "Ground-truth fit"), (f"RGB_{nb['cond']}", "Camera only"), (f"RGBpRF_{nb['cond']}", "Ours")]
    for i, (key, lab) in enumerate(labs):
        sub = g2[i].subgridspec(1, 2, wspace=0.0)
        for j in range(2):
            a, b = cols[2 * i + j]
            ax = fig.add_subplot(sub[j]); ax.imshow(im[388:862, a - 8:b + 8]); off(ax)
        ax = fig.add_subplot(g2[i]); ax.axis("off")
        ax.set_title(f"{lab}, knee {nb[key]['knee_r_deg']:.0f}°, fit residual {nb[key]['residual_mm']:.0f} mm",
                     fontsize=6.5, pad=1)
    fig.text(0.0, 0.445, f"(c) SKEL skin and bones fitted to each pose, same session, {nb['cond']} camera, frame {nb['frame']}",
             fontsize=7, va="top")
    return save(fig, "f4_coaching_biomech")

def f5():
    res = {s: json.load(open(f"{E10}/e10b_{s}.json"))["cross40"]["results"] for s in ["orig", "aug2"]}
    M = json.load(open(f"{E10}/e10b_matched.json"))["matched_levels"]["matched"]
    AK = [("att0", 0), ("attp0p5", .5), ("attp1", 1), ("attp1p5", 1.5), ("attp2", 2), ("attp3", 3), ("attp4", 4),
          ("attp5", 5), ("attp6", 6), ("attp8", 8), ("attp10", 10)]
    BK = [("clean", 0), ("rf_blackout25", 25), ("rf_blackout50", 50), ("rf_blackout75", 75), ("rf_blackout100", 100)]
    SER = [("rad", "orig", "rf", "-"), ("ours", "orig", "ours", "-"), ("aug", "aug2", "ours", "-"),
           ("cam", "orig", "rgb", (0, (3, 1.5)))]
    fig = plt.figure(figsize=(TW, 1.95))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.92], wspace=0.34, left=0.075, right=0.995, top=0.78, bottom=0.2)
    for j, (keys, xl, title) in enumerate([(AK, "radar attenuation (dB)", "(a) Radar cover, whole session"),
                                           (BK, "radar steps missing (%)", "(b) Radar missing on some steps")]):
        ax = fig.add_subplot(gs[j])
        for c, s, m, ls in SER:
            ax.plot([x for _, x in keys], [res[s][k][m]["mpjpe"] for k, _ in keys], color=C[c], ls=ls, lw=1.1,
                    marker="o", ms=2.3, mec="w", mew=0.3)
        ax.set_yscale("log"); ax.set_ylim(43, 155); ax.minorticks_off()
        ax.set_yticks([45, 50, 60, 80, 100, 140]); ax.set_yticklabels(["45", "50", "60", "80", "100", "140"])
        ax.grid(axis="y", color="#ececec", lw=0.5); ax.set_axisbelow(True)
        ax.set_xlabel(xl); ax.set_title(title, loc="left", x=-0.12)
        if j == 0:
            ax.set_ylabel("MPJPE (mm, log scale)")
            lo, hi = min(v["A_dB"] for v in M.values()), max(v["A_dB"] for v in M.values())
            ax.axvspan(lo, hi, color="#dcdcdc", alpha=0.6, lw=0)
            ax.text((lo + hi) / 2, 145, "real covers", ha="center", va="top", fontsize=6, color=C["muted"])
            ax.set_xticks([0, 2, 4, 6, 8, 10])
        else:
            ax.set_xticks([0, 25, 50, 75, 100])

    r1 = json.load(open(f"{EXP}/e1_centered/results/results_s10b_ci.json"))
    ax = fig.add_subplot(gs[2])
    for dx, key, c in [(-0.13, "RF only|-", "rad"), (0.13, "RGB+RF|blackout75", "ours")]:
        for i, e in enumerate(["E01", "E02", "E03", "E04"]):
            a, b = r1[f"loeo_{e}"][key]["all"]["mmw_s9"], r1[f"loeo_{e}"][key]["all"]["mmwc_s10"]
            ax.annotate("", xy=(i + dx, b), xytext=(i + dx, a),
                        arrowprops=dict(arrowstyle="-|>", color=C[c], lw=0.9, mutation_scale=5, shrinkA=1.5, shrinkB=1.2))
            ax.plot(i + dx, a, "o", mfc="w", mec=C[c], ms=3.2, mew=0.9)
            ax.plot(i + dx, b, "o", color=C[c], ms=3.2, mec="w", mew=0.3)
    ax.set_xticks(range(4), ["E01", "E02", "E03", "E04"]); ax.set_xlim(-0.5, 3.5); ax.set_ylim(55, 102)
    ax.set_xlabel("held-out room"); ax.set_ylabel("MPJPE (mm)")
    ax.grid(axis="y", color="#ececec", lw=0.5); ax.set_axisbelow(True)
    ax.set_title("(c) Person-centered radar", loc="left", x=-0.2)
    hs = [Line2D([], [], color=C[c], ls=ls, lw=1.1, marker="o", ms=2.3) for c, _, _, ls in SER]
    ls_ = ["Radar only", "Ours", "Ours, trained with radar faults", "Camera only"]
    hs += [Line2D([], [], color="0.35", marker="o", mfc="w", ls="", ms=3.2), Line2D([], [], color="0.35", marker="o", ls="", ms=3.2)]
    ls_ += ["fixed radar box", "person-centered"]
    fig.legend(hs, ls_, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.53, 0.865), fontsize=6.2,
               columnspacing=0.7, handlelength=1.4)
    return save(fig, "f5_rf_failure")

def f6():
    import zipfile
    F = fwd(); gt = F["gt"]; zf = zipfile.ZipFile(Q.ZIP)
    sel = json.load(open(f"{QD}/selected_examples.json"))["random_grid"]
    cdf = json.load(open(f"{QD}/fig234_numbers.json"))["gain_cdf_seed0"]
    fig = plt.figure(figsize=(TW, 2.62))
    names = {"clean": "Clean camera", "dark": "Dark camera", "blackout75": "Blocked steps"}
    lw_, tw_, th = 0.64, 1.215, 0.6
    for r, cond in enumerate(["clean", "dark", "blackout75"]):
        tiles = [g for g in sel if g["cond"] == cond]; assert len(tiles) == 4
        y0 = r * 0.82
        ftext(fig, 0.0, y0 + 0.2, f"{names[cond]}\n{100 * cdf[cond]['frac_gain_positive']:.0f}% of all\nframes better",
              fontsize=6.5, linespacing=1.2)
        for cc, g in enumerate(tiles):
            k, t = g["seq_idx"], g["step"]; x0 = lw_ + cc * tw_
            a0 = axin(fig, x0, y0 + 0.13, 0.42, th)
            if cond == "blackout75":
                blocked_img(a0)
            else:
                img = Q.load_frame(g["seq"], int(Q.FRAMES[t]), zf) / 255.0
                if cond == "dark":
                    dark_tile(a0, Q.degrade_dark(img * 255.0, t)[:, 120:520], (0.45, 0.0, 0.55, 0.45))
                else:
                    a0.imshow(img[:, 120:520]); off(a0)
            Ps = (gt[k][t], F[f"rgb_s0_{cond}"][k][t].astype(np.float32), F[f"ours_s0_{cond}"][k][t].astype(np.float32))
            a1, a2 = axin(fig, x0 + 0.44, y0 + 0.13, 0.5, th), axin(fig, x0 + 0.95, y0 + 0.13, 0.22, th)
            skel(a1, Ps, "front", lw=0.8); skel(a2, Ps, "side", lw=0.8)
            er, eo = [1000 * np.linalg.norm(p - Ps[0], axis=-1).mean() for p in Ps[1:]]
            assert abs(er - g["rgb_mm_seed0"]) < 0.5 and abs(eo - g["ours_mm_seed0"]) < 0.5
            ftext(fig, x0 + 0.58, y0, f"camera {er:.0f}, ours {eo:.0f} mm", fontsize=6, ha="center")
    h, l = pose_legend()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.55, -0.01), fontsize=6.5)
    return save(fig, "f6_random_frames")

def f7():
    n = json.load(open(f"{QD}/fig6789_numbers.json"))
    im = np.asarray(Image.open(f"{QD}/fig7_room_radar_density.png").convert("RGB"))[88:748]
    h0, w0 = im.shape[:2]
    fig = plt.figure(figsize=(TW, TW * h0 / w0 + 0.2))
    ax = fig.add_axes([0, 0, 1, (TW * h0 / w0) / (TW * h0 / w0 + 0.2)]); ax.imshow(im); off(ax)
    centers = [325, 800, 1277, 1755]
    for e, xc in zip(["E01", "E02", "E03", "E04"], centers):
        v = n[f"fig7_{e}"]["mean_lateral_every5th_m"]
        ax.text(xc, -6, f"{e}, mean lateral {v:+.2f} m".replace("-", "−"), ha="center", va="bottom", fontsize=6.5)
    return save(fig, "f7_room_radar_density")

if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    todo = sys.argv[1:] or ["f1", "f2", "f3", "f4", "f5", "f6", "f7"]
    for name in todo:
        globals()[name]()
