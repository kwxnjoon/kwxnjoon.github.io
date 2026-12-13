import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import io, json, os, zipfile
from multiprocessing import Pool
import numpy as np
from PIL import Image

OUT_DIR = os.path.join(os.environ.get("OUT_DIR", "out"), "demo/rgb")
DATA = os.path.join(os.environ.get("OUT_DIR", "out"), "demo/export/demo_data_final.json")
ROOT = os.environ.get("MMFI_ROOT", "data/MMFi")
RGB_ZIP = f"{ROOT}/all_images.zip"
OCC_FRAC, OCC_WIDEN = 0.5, 0.2
DARK_SCALE, DARK_NOISE = 0.05, 5.0 / 255.0
CONDS = ["clean", "occluded", "dark"]
FRAMES = list(range(1, 296, 3))
TW, TH, COLS = 180, 240, 10
ROWS = (len(FRAMES) + COLS - 1) // COLS

def degrade(x, cond, kp_ref, rng):
    if cond == "occluded":
        x0, y0 = kp_ref.min(0); x1, y1 = kp_ref.max(0)
        w = x1 - x0; ymid = y0 + (1 - OCC_FRAC) * (y1 - y0)
        xa, xb = int(max(0, x0 - OCC_WIDEN * w)), int(min(x.shape[1], x1 + OCC_WIDEN * w))
        x[int(ymid):, xa:xb] = 0.5
    elif cond == "dark":
        x = np.clip(x * DARK_SCALE + rng.standard_normal(x.shape).astype(np.float32) * DARK_NOISE, 0, 1)
    return x

def crop_box(kp):
    xs = kp[:, 0::3] * 640 + 320; ys = kp[:, 1::3] * 640 + 240; cf = kp[:, 2::3] > 0.3
    x0, x1, y0, y1 = xs[cf].min(), xs[cf].max(), ys[cf].min(), ys[cf].max()
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    h = max((y1 - y0) * 1.25, (x1 - x0) * 1.25 * 4 / 3); h = min(h, 480.0); w = h * 3 / 4
    cx = min(max(cx, w / 2), 640 - w / 2); cy = min(max(cy, h / 2), 480 - h / 2)
    return [float(cx - w / 2), float(cy - h / 2), float(w), float(h)]

def job(args):
    seq, box = args
    zf = zipfile.ZipFile(RGB_ZIP); p = seq.replace("_", "/")
    sheets = {c: Image.new("RGB", (TW * COLS, TH * ROWS)) for c in CONDS}
    rng = np.random.default_rng(0)
    for i, f in enumerate(FRAMES):
        img = np.asarray(Image.open(io.BytesIO(zf.read(f"MMFi_Defaced_RGB/{p}/rgb/frame{f:03d}.png"))).convert("RGB"), dtype=np.float32) / 255.0
        kp_ref = np.load(f"{ROOT}/{p}/rgb/frame{f:03d}.npy")
        for c in CONDS:
            x = degrade(img.copy(), c, kp_ref, rng)
            im = Image.fromarray((x * 255 + 0.5).astype(np.uint8)).crop((int(box[0]), int(box[1]), int(box[0] + box[2]), int(box[1] + box[3]))).resize((TW, TH), Image.BILINEAR)
            sheets[c].paste(im, ((i % COLS) * TW, (i // COLS) * TH))
    for c in CONDS:
        sheets[c].save(f"{OUT_DIR}/{seq}_{c}.jpg", quality=70, optimize=True)
    return seq

if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    D = json.load(open(DATA))
    jobs = []
    for c in D["clips"]:
        kp = np.frombuffer(__import__("base64").b64decode(c["kp"][0]), dtype=np.float16).astype(np.float32).reshape(99, 51)
        jobs.append((c["seq"], crop_box(kp)))
    with Pool(16) as pool:
        print(pool.map(job, jobs))
    man = {"tile": [TW, TH], "cols": COLS, "rows": ROWS, "conds": CONDS, "frames": FRAMES,
           "kp_norm": "px = x*640+320, py = y*640+240",
           "clips": {s: {"box_px": b, "box_norm": [(b[0] - 320) / 640, (b[1] - 240) / 640, b[2] / 640, b[3] / 640],
                         "files": [f"rgb/{s}_{c}.jpg" for c in CONDS]} for s, b in jobs}}
    json.dump(man, open(f"{OUT_DIR}/manifest.json", "w"), indent=1)
    fm = {f"rgb/{s}_{c}.jpg": f"{OUT_DIR}/{s}_{c}.jpg" for s, _ in jobs for c in CONDS}
    json.dump(fm, open(f"{OUT_DIR}/files_map.json", "w"), indent=1)
    print(round(sum(os.path.getsize(v) for v in fm.values()) / 1e6, 2), "MB")
