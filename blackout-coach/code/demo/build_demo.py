import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import base64, json, os

OUT_DIR = os.path.join(os.environ.get("OUT_DIR", "out"), "demo")
tpl = open(f"{OUT_DIR}/demo_template.html").read()
data = open(f"{OUT_DIR}/export/demo_data_final.json").read().replace("</", "<\\/")
man = json.load(open(f"{OUT_DIR}/rgb/manifest.json"))
fmap = json.load(open(f"{OUT_DIR}/rgb/files_map.json"))

def rgb_js(inline):
    src = {k: ("data:image/jpeg;base64," + base64.b64encode(open(v, "rb").read()).decode()) if inline else k for k, v in fmap.items()}
    return json.dumps(dict(man, src=src)).replace("</", "<\\/")

smap = json.load(open(f"{OUT_DIR}/skel/files_map.json"))
skel_link = json.dumps({os.path.basename(k)[:-5]: k for k in smap})
skel_inline = "{" + ",".join(json.dumps(os.path.basename(k)[:-5]) + ":" + open(v).read() for k, v in smap.items()) + "}"
body = tpl.replace("__DATA__", data)
assert "__DATA__" not in body
open(f"{OUT_DIR}/blackout_coach_web.html", "w").write(body.replace("__RGB__", rgb_js(False)).replace("__SKEL__", skel_link))
head = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n</head>\n<body>\n')
open(f"{OUT_DIR}/blackout_coach_standalone.html", "w").write(head + body.replace("__RGB__", rgb_js(True)).replace("__SKEL__", skel_inline) + "\n</body>\n</html>\n")
for f in ["blackout_coach_web.html", "blackout_coach_standalone.html"]:
    print(f, round(os.path.getsize(f"{OUT_DIR}/{f}") / 1e6, 2), "MB")
