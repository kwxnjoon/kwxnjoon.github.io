import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
from PIL import Image

OUT_DIR = os.path.join(os.environ.get("OUT_DIR", "out"), "report_assets/neurips_figs")
Q = os.path.join(os.environ.get("OUT_DIR", "out"), "final_qualitative")
S = os.path.join(os.environ.get("OUT_DIR", "out"), "final_slides/figs")
GAP = 30

def trim(im, pad=6):
    im = im.convert("RGB")
    g = im.convert("L").point(lambda v: 255 if v < 245 else 0)
    b = g.getbbox()
    if b:
        im = im.crop((max(0, b[0] - pad), max(0, b[1] - pad), min(im.width, b[2] + pad), min(im.height, b[3] + pad)))
    return im

def hrow(ims, h):
    ims = [i.resize((round(i.width * h / i.height), h), Image.LANCZOS) for i in ims]
    W = sum(i.width for i in ims) + GAP * (len(ims) - 1)
    out = Image.new("RGB", (W, h), "white"); x = 0
    for i in ims:
        out.paste(i, (x, 0)); x += i.width + GAP
    return out

def vstack(ims):
    W = max(i.width for i in ims)
    ims = [i.resize((W, round(i.height * W / i.width)), Image.LANCZOS) for i in ims]
    out = Image.new("RGB", (W, sum(i.height for i in ims) + GAP * (len(ims) - 1)), "white"); y = 0
    for i in ims:
        out.paste(i, (0, y)); y += i.height + GAP
    return out

q2 = hrow([trim(Image.open(f"{OUT_DIR}/f6_random_frames.png")), trim(Image.open(f"{Q}/fig3_failure_cases.png"))], 1600)
q2.save(f"{OUT_DIR}/q2_random_and_failures.png", dpi=(300, 300))

top = hrow([trim(Image.open(f"{Q}/fig2_correction_interpretability.png")),
            trim(Image.open(f"{S}/q_phone_light_split.png")), trim(Image.open(f"{S}/demo_phone_dark_crop.png"))], 1400)
q3 = top
q3.save(f"{OUT_DIR}/q3_gate_demo_rooms.png", dpi=(300, 300))
print(q2.size, q3.size)
