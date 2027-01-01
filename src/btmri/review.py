"""Build a local page for checking flagged pairs by eye: python -m btmri.review

Opens offline from data/review/review.html. It stays out of git because it contains scans.
The sample focuses on the weakest matches, where a mistake is most likely.
"""

import base64
import html
import io
import json

import pandas as pd
from PIL import Image

from btmri.data import DATA

OUT = DATA / "review"
FLIP = {
    "none": [], "left-right": [Image.Transpose.FLIP_LEFT_RIGHT],
    "top-bottom": [Image.Transpose.FLIP_TOP_BOTTOM], "180 deg": [Image.Transpose.ROTATE_180],
}


def sample_pairs(seed: int = 0) -> pd.DataFrame:
    p = pd.read_csv(DATA / "processed/pairs.csv")
    links = pd.read_csv(DATA.parent / "splits/links.csv", dtype=str)
    lab = links["label"].to_numpy(object)
    p["label_i"], p["label_j"] = lab[p["i"]], lab[p["j"]]
    copy = p[(p["level"] == "copy") & ~p["same_file"]]
    weak = copy[(copy["edge"] < 0.93) & (copy["pixel"] < 0.97)]
    parts = {
        "weak copy": weak.sample(min(40, len(weak)), random_state=seed),
        "typical copy": copy.sample(20, random_state=seed),
        "label conflict": copy[copy["label_i"] != copy["label_j"]].drop_duplicates("i").head(20),
        "suspect": p[p["level"] == "suspect"].sample(40, random_state=seed),
    }
    return pd.concat([d.assign(kind=k) for k, d in parts.items()], ignore_index=True)


def picture(path: str, flip: str = "none", size: int = 260) -> Image.Image:
    im = Image.open(DATA / path).convert("L").resize((size, size))
    for op in FLIP[flip]:
        im = im.transpose(op)
    return im


def data_uri(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


PAGE = """<!doctype html><meta charset="utf-8"><title>Pair review</title>
<style>body{font:16px system-ui;margin:0;background:#111;color:#eee}
header{position:sticky;top:0;background:#111;padding:12px 20px;border-bottom:1px solid #444}
article{padding:16px 20px;border-bottom:1px solid #333}img{width:260px;margin-right:8px}
button{font:inherit;padding:6px 14px;margin:8px 8px 0 0;background:#333;color:#eee;border:1px solid #666;border-radius:6px}
button.on{background:#2f6fde;border-color:#2f6fde}small{color:#bbb}</style>
<header><b>Is this the same scan?</b> The right image is already flipped to line up with the left one.
Neighbouring slices of one patient are "different". <span id="n"></span>
<button onclick="save()">Download answers (CSV)</button></header><main></main>
<script>const P=__DATA__,K="btmri-review",A=JSON.parse(localStorage.getItem(K)||"{}");
const main=document.querySelector("main");
P.forEach((p,k)=>{const a=document.createElement("article");
a.innerHTML=`<div><b>${k+1}. ${p.kind}</b> <small>${p.info}</small></div><img src="${p.a}"><img src="${p.b}"><div></div>`;
["same","different","unsure"].forEach(v=>{const b=document.createElement("button");b.textContent=v;
b.onclick=()=>{A[p.id]=v;localStorage.setItem(K,JSON.stringify(A));draw()};b.dataset.k=p.id;b.dataset.v=v;a.lastChild.append(b)});
main.append(a)});
function draw(){document.querySelectorAll("article button").forEach(b=>b.classList.toggle("on",A[b.dataset.k]===b.dataset.v));
document.getElementById("n").textContent=P.filter(p=>A[p.id]).length+" / "+P.length+" done. "}
function save(){const r=["path_i,path_j,kind,answer",...P.map(p=>[p.pi,p.pj,p.kind,A[p.id]||""].map(x=>'"'+x+'"').join(","))];
const l=document.createElement("a");l.href=URL.createObjectURL(new Blob([r.join("\\n")],{type:"text/csv"}));l.download="pair_review.csv";l.click()}
draw()</script>"""


def main() -> None:
    items = []
    for r in sample_pairs().itertuples():
        info = f"{r.label_i} / {r.label_j}, flip {r.flip}, pixel {r.pixel:.3f}, edge {r.edge:.3f}, CNN {r.cnn:.2f}"
        items.append({
            "id": f"{r.path_i}|{r.path_j}", "kind": r.kind, "info": html.escape(info), "pi": r.path_i,
            "pj": r.path_j, "a": data_uri(picture(r.path_i)), "b": data_uri(picture(r.path_j, r.flip)),
        })
    OUT.mkdir(exist_ok=True)
    (OUT / "review.html").write_text(PAGE.replace("__DATA__", json.dumps(items)))
    print(f"{len(items)} pairs -> {OUT / 'review.html'}")


if __name__ == "__main__":
    main()
