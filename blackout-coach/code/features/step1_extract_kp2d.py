import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import argparse
import io
import os
import zipfile

import numpy as np
import torch
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = os.environ.get("MMFI_ROOT", "data/MMFi")
RGB_ZIP = f"{ROOT}/all_images.zip"
OUT_DIR = os.path.join(os.environ.get("OUT_DIR", "out"), "rgb_wifi_compare/kp2d")
CONDS = ["clean", "occ", "dark"]
OCC_FRAC, OCC_WIDEN = 0.5, 0.2
DARK_SCALE, DARK_NOISE = 0.05, 5.0 / 255.0

def degrade(img, cond, kp_ref, rng):
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
    if cond == "occ":
        x0, y0 = kp_ref.min(0); x1, y1 = kp_ref.max(0)
        w = x1 - x0; ymid = y0 + (1 - OCC_FRAC) * (y1 - y0)
        xa, xb = int(max(0, x0 - OCC_WIDEN * w)), int(min(x.shape[2], x1 + OCC_WIDEN * w))
        x[:, int(ymid):, xa:xb] = 0.5
    elif cond == "dark":
        x = (x * DARK_SCALE + torch.randn(x.shape, generator=rng) * DARK_NOISE).clamp(0, 1)
    return x

class Frames(Dataset):
    def __init__(self, items):
        self.items = items
        self.zf = None

    def __len__(self):
        return len(self.items) * len(CONDS)

    def __getitem__(self, i):
        if self.zf is None:
            self.zf = zipfile.ZipFile(RGB_ZIP)
        (seq, f), c = self.items[i // len(CONDS)], i % len(CONDS)
        img = Image.open(io.BytesIO(self.zf.read(f"MMFi_Defaced_RGB/{seq}/rgb/frame{f:03d}.png"))).convert("RGB")
        kp_ref = np.load(f"{ROOT}/{seq}/rgb/frame{f:03d}.npy")
        rng = torch.Generator().manual_seed(i)
        return degrade(img, CONDS[c], kp_ref, rng), i

def collate(b):
    return [x[0] for x in b], torch.tensor([x[1] for x in b])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="E01")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--max_seqs", type=int, default=0)
    ap.add_argument("--subjects", default="", help="comma-separated subject ids, empty = all")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    seqs = sorted(f"{args.env}/{s}/{a}" for s in os.listdir(f"{ROOT}/{args.env}")
                  for a in os.listdir(f"{ROOT}/{args.env}/{s}"))
    if args.subjects:
        seqs = [s for s in seqs if s.split("/")[1] in args.subjects.split(",")]
    seqs = [s for s in seqs if not os.path.exists(f"{OUT_DIR}/{s.replace('/', '_')}.npz")]
    if args.max_seqs:
        seqs = seqs[:args.max_seqs]
    frames = list(range(1, 298, args.stride))
    model = torchvision.models.detection.keypointrcnn_resnet50_fpn(weights="DEFAULT").cuda().eval()
    for seq in seqs:
        items = [(seq, f) for f in frames]
        out = np.zeros((len(CONDS), len(frames), 17, 3), np.float32)
        dl = DataLoader(Frames(items), batch_size=24, num_workers=12, collate_fn=collate)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for imgs, idx in dl:
                preds = model([x.cuda(non_blocking=True) for x in imgs])
                for p, i in zip(preds, idx.tolist()):
                    if len(p["scores"]) == 0:
                        continue
                    k = p["scores"].argmax()
                    kp = p["keypoints"][k].float().cpu().numpy()
                    kp[:, 2] = p["keypoints_scores"][k].float().sigmoid().cpu().numpy()
                    out[i % len(CONDS), i // len(CONDS)] = kp
        np.savez_compressed(f"{OUT_DIR}/{seq.replace('/', '_')}.npz", kp=out, frames=np.array(frames), conds=np.array(CONDS))
        print(seq, flush=True)

if __name__ == "__main__":
    main()
