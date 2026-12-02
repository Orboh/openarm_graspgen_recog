#!/usr/bin/env python3
"""撮った回で、切り出し（YOLOE・Mirage）と材質（SigLIP2・Mirage）を比べる。**腕もカメラも使わない。** 撮った回は書き換えない。

2026-12-02・作業者: Sun（Kota の PC の Claude Code から）。Mirage（grasp/mirage_seg.py）で YOLOE と SigLIP2 を置き換えられるかを、
実機の前に撮った回で確かめる。切り出しの組（--variants）ごとに thor_snap.py の pick_target をそのまま回し（対象の選び方は同じ）、
選ばれた物の切り抜きを SigLIP2 と Mirage の両方で材質に分ける。組み合わせ（切り出し × 材質）は report で出す。

    # 切り出しの venv（YOLOE・SigLIP2・Mirage が入っている）で打つ
    PYTHONPATH=$PWD ~/work/recog/.venv/bin/python grasp/tools/eval_perception.py run --limit 5      # まず 5 回
    PYTHONPATH=$PWD ~/work/recog/.venv/bin/python grasp/tools/eval_perception.py run                # 全部（約 30 分）
    # 出た <out>/labels.html をブラウザで開いて正解を付け、labels.json を <out> に保存してから
    PYTHONPATH=$PWD ~/work/recog/.venv/bin/python grasp/tools/eval_perception.py report <out>

- 撮った回は --src（既定 ~/openarm_graspgen_recog/grasp/runs）の cap_*（color.png・depth.npy・intrinsics.json がある物）。
  入力だけを <out>/<組>/<回>/ に写して、そこで pick_target を回す（元の pick.json などを上書きしない）
- ハンドアイは、撮った頃（11-23〜11-28）の物（--tbc・既定 grasp/config/sites/kitakyushu-collect.T_base_cam.20261122.json）
- 切り出しの引数は run_pipeline.sh の SNAP_ARGS と同じ。腕の点を消す --self-q・置いた物を外す --exclude-xy は使わない（どの組も同じ）
- 組の書き方: yoloe・mirage（Mirage の既定の conf）・mirage@0.2（GRASP_MIRAGE_CONF=0.2）。1 枚の試しでは、アルミのバーは
  conf 0.05 でだけ出た（2026-12-02）ので、既定で 3 つの conf を比べる
"""
from __future__ import annotations

import argparse
import base64
import glob
import json
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
RUNS = os.path.join(REPO, "grasp", "runs")
SNAP_ARGS = "--band 0.12,0.50,-0.50,0.50 --zmin 0.22 --zmax 0.70 --hmax 0.15 --isolation-gap 0.05".split()
INPUTS = ("color.png", "depth.npy", "intrinsics.json", "floor_plane.json")
MASK_Q = ("good", "partial", "merged", "split", "not_object")  # 正解の付け方（labels.html）
MATS = ("metal", "wood", "composite", "other")


def list_caps(src: str, limit: int | None) -> list[str]:
    """入力の揃った撮った回を古い順に並べ、--limit があれば全体から等間隔に選ぶ。"""
    caps = sorted(os.path.basename(p) for p in glob.glob(os.path.join(src, "cap_*"))
                  if all(os.path.exists(os.path.join(p, f)) for f in INPUTS[:3]))
    if limit and limit < len(caps):
        caps = [caps[int(i)] for i in np.linspace(0, len(caps) - 1, limit).round()]
    return caps


def set_variant(v: str) -> None:
    """組の名前（yoloe・mirage・mirage@0.2・mirage+kw・mirage@0.2+kw）を環境変数にする。

    +kw が付けば Mirage に机の物の語（mirage_seg.DEFAULT_KEYWORDS）を渡し、付かなければ渡さない（素の Mirage）。
    """
    v, kw = (v[:-3], True) if v.endswith("+kw") else (v, False)
    seg, _, conf = v.partition("@")
    os.environ["GRASP_SEGMENTER"] = seg
    if conf:
        os.environ["GRASP_MIRAGE_CONF"] = conf
    else:
        os.environ.pop("GRASP_MIRAGE_CONF", None)
    if kw:
        os.environ.pop("GRASP_MIRAGE_KEYWORDS", None)  # 既定の語
    else:
        os.environ["GRASP_MIRAGE_KEYWORDS"] = "none"


def gpu_load_mb(fn) -> float | None:
    """fn() で GPU に載った量 [MB]（torch の割り当てだけ）。GPU が無ければ None。"""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        torch.cuda.synchronize(); before = torch.cuda.memory_allocated()
        fn()
        torch.cuda.synchronize()
        return round((torch.cuda.memory_allocated() - before) / 2**20, 1)
    except Exception:  # noqa: BLE001
        return None


def run(a) -> str:
    import cv2
    from grasp import classification, mirage_seg, segment
    from grasp.tools import thor_snap
    from grasp.tools.recog_server import call_main

    os.environ["GRASP_T_BASE_CAM"] = os.path.abspath(a.tbc)
    os.environ["GRASP_MATERIAL"] = "siglip2"  # pick_target の中は SigLIP2。Mirage の材質は同じ切り抜きで後から当てる
    out = a.out or os.path.join(RUNS, "eval_perception_" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
    os.makedirs(out, exist_ok=True)
    caps = list_caps(os.path.expanduser(a.src), a.limit)
    variants = a.variants.split(",")
    prev = os.path.join(out, "meta.json")
    if os.path.exists(prev):  # 同じ out に組を足す: 撮った回は前と同じにし、済んだ（組・回）は回さない
        old = json.load(open(prev))
        caps = old["caps"]
        variants = old["variants"] + [v for v in variants if v not in old["variants"]]
    print(f"[eval] 撮った回 {len(caps)}・組 {variants} → {out}", flush=True)

    # 読み込みと GPU に載る量（Mirage は CPU だけ）。1 回目の推論の準備もここで済ませる
    meta = {"caps": caps, "variants": variants, "tbc": os.environ["GRASP_T_BASE_CAM"], "src": a.src, "load": {}}
    t = time.time()  # YOLOE は 1 回目の推論で GPU に載るので、そこまで測る
    meta["load"]["yoloe_gpu_mb"] = gpu_load_mb(lambda: segment._yoloe().predict(
        source=np.zeros((480, 640, 3), np.uint8), save=False, verbose=False, device=os.environ.get("GRASP_RECOG_DEVICE", "cuda")))
    meta["load"]["yoloe_s"] = round(time.time() - t, 1)
    t = time.time(); meta["load"]["siglip2_gpu_mb"] = gpu_load_mb(classification._load); meta["load"]["siglip2_s"] = round(time.time() - t, 1)
    t = time.time(); mirage_seg._model(); meta["load"]["mirage_s"] = round(time.time() - t, 1); meta["load"]["mirage_gpu_mb"] = 0.0
    gray = np.full((64, 64, 3), 128, np.uint8)
    classification.classify_material_siglip2(gray); mirage_seg.classify_material_mirage(gray)
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)

    stats = {}
    orig = segment.segment_masks

    def timed(d):  # pick_target は呼ぶたびに grasp.segment から読むので、ここで包めば切り出しだけの時間が取れる
        t0 = time.time(); r = orig(d); stats["seg_s"] = time.time() - t0; stats["n_masks"] = int(len(r[0])); return r
    segment.segment_masks = timed

    res_path = os.path.join(out, "results.jsonl")
    done = {(r["variant"], r["cap"]) for r in map(json.loads, open(res_path))} if os.path.exists(res_path) else set()
    for v in variants:
        set_variant(v)
        for k, cap in enumerate(caps):
            if (v, cap) in done:
                continue
            d = os.path.join(out, v, cap)
            os.makedirs(d, exist_ok=True)
            for f in INPUTS:
                s = os.path.join(os.path.expanduser(a.src), cap, f)
                if os.path.exists(s):
                    shutil.copy2(s, d)
            stats.clear()
            t0 = time.time()
            rc, so = call_main(thor_snap, ["--cap", os.path.relpath(d, RUNS), "--no-view", *SNAP_ARGS, "--yoloe"])
            row = {"cap": cap, "variant": v, "rc": rc, "snap_s": round(time.time() - t0, 3),
                   "seg_s": round(stats.get("seg_s", float("nan")), 3), "n_masks": stats.get("n_masks")}
            pj = os.path.join(d, "pick.json")
            if rc == 0 and os.path.exists(pj):
                p = json.load(open(pj)); ch = p["chosen"]
                row.update(n_cands=len(p["cands"]), isolated=ch.get("isolated"), top=ch.get("top"), centroid=ch.get("centroid"),
                           seg_name=ch.get("seg_name"), mask_px=int((cv2.imread(os.path.join(d, "mask.png"), 0) > 0).sum()))
                crop = cv2.imread(os.path.join(d, "material_crop.png"))
                for name, fn in (("siglip2", classification.classify_material_siglip2), ("mirage", mirage_seg.classify_material_mirage)):
                    t1 = time.time(); lab, conf = fn(crop)
                    row[f"mat_{name}"], row[f"mat_{name}_conf"], row[f"mat_{name}_s"] = lab, round(conf, 3), round(time.time() - t1, 3)
            else:
                row["err"] = so.strip().splitlines()[-1][:200] if so.strip() else f"rc={rc}"
            with open(res_path, "a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"[eval] {v} {k + 1}/{len(caps)} {cap}: rc={rc} masks={row.get('n_masks')} "
                  f"{row.get('mat_siglip2', '-')}/{row.get('mat_mirage', '-')} seg {row['seg_s']}s", flush=True)
    write_sheet(out)
    return out


def load(out: str):
    rows = [json.loads(l) for l in open(os.path.join(out, "results.jsonl"))]
    meta = json.load(open(os.path.join(out, "meta.json")))
    return rows, meta


def chosen_mask(out, v, cap):
    import cv2
    p = os.path.join(out, v, cap, "mask.png")  # 対象を選べなかった回には無い
    return cv2.imread(p, 0) > 0 if os.path.exists(p) else None


def iou(a, b) -> float:
    return float((a & b).sum() / max((a | b).sum(), 1))


def groups(out, variants, cap):
    """同じ回で、選ばれた mask が重なる（IoU ≥ 0.5）組を 1 つの物にまとめる → [[組, ...], ...]。"""
    gs = []
    for v in variants:
        m = chosen_mask(out, v, cap)
        if m is None:
            continue
        for g in gs:
            if iou(chosen_mask(out, g[0], cap), m) >= 0.5:
                g.append(v); break
        else:
            gs.append([v])
    return gs


SHEET_VARIANTS = "yoloe,mirage+kw,mirage@0.2+kw"  # 正解を付ける組（全部の組だと 1 回に 6 つ答えることになり多すぎる）


def sheet_variants(out: str) -> list[str]:
    """labels.html を作ったときの組（report は正解をこの組でまとめる）。"""
    p = os.path.join(out, "sheet.json")
    return json.load(open(p))["variants"] if os.path.exists(p) else load(out)[1]["variants"]


def write_sheet(out: str, n: int = 80, variants: str = SHEET_VARIANTS) -> str:
    """正解を付ける HTML（回ごとに、各組の選んだ物の輪郭・切り抜き・mask の良し悪し・材質）。labels.json を書き出すボタン付き。"""
    import cv2
    rows, meta = load(out)
    variants = [v for v in variants.split(",") if v in meta["variants"]]
    caps = meta["caps"]
    json.dump({"variants": variants}, open(os.path.join(out, "sheet.json"), "w"))
    caps = [caps[int(i)] for i in np.linspace(0, len(caps) - 1, min(n, len(caps))).round()] if caps else []
    cols = [(0, 0, 255), (255, 128, 0), (0, 200, 0), (255, 0, 255), (0, 200, 255)]
    os.makedirs(os.path.join(out, "sheet"), exist_ok=True)

    def b64(img):
        return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1]).decode()
    items = []
    for cap in caps:
        img = cv2.imread(os.path.join(out, variants[0], cap, "color.png"))
        if img is None:
            continue
        for i, v in enumerate(variants):
            m = chosen_mask(out, v, cap)
            if m is not None:
                cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(img, cs, -1, cols[i % len(cols)], 2)
        objs = []
        for g in groups(out, variants, cap):
            crop = cv2.imread(os.path.join(out, g[0], cap, "material_crop.png"))
            objs.append({"variants": g, "crop": b64(crop) if crop is not None else ""})
        items.append({"cap": cap, "img": b64(img), "objs": objs,
                      "none": [v for v in variants if chosen_mask(out, v, cap) is None]})
    legend = " ".join(f'<span style="color:rgb{tuple(reversed(cols[i % len(cols)]))}">■ {v}</span>' for i, v in enumerate(variants))
    page = SHEET.replace("__DATA__", json.dumps(items)).replace("__LEGEND__", legend) \
        .replace("__MASKQ__", json.dumps(MASK_Q)).replace("__MATS__", json.dumps(MATS)).replace("__KEY__", os.path.basename(out))
    path = os.path.join(out, "labels.html")
    open(path, "w").write(page)
    print(f"[eval] 正解を付ける画面: {path}（{len(items)} 回）")
    return path


SHEET = """<!doctype html><html lang="en" translate="no"><head><meta charset="utf-8"><meta name="google" content="notranslate">
<title>Perception labels</title>
<style>body{font:14px sans-serif;margin:16px;background:#fff;color:#111}.cap{border-top:1px solid #ccc;padding:8px 0}
img.f{max-width:640px;width:100%}.o{display:inline-block;vertical-align:top;margin:6px 12px 6px 0}.o img{height:120px}
label{margin-right:8px}#bar{position:sticky;top:0;background:#fff;padding:6px 0}</style></head><body>
<div id="bar"><b>Outline colours:</b> __LEGEND__ &nbsp; <button onclick="save()">Download labels.json</button> <span id="n"></span></div>
<p>For each object, choose its <b>material</b>. For each segmenter, choose whether the outline is the <b>whole object</b>
(good), part of it (partial), several objects merged (merged), one object split (split), or not an object (not_object).</p>
<div id="c"></div><script>
const D=__DATA__, Q=__MASKQ__, M=__MATS__, KEY="eval-labels-__KEY__";
let L={}; try{L=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){}
function radios(name,opts){return opts.map(o=>`<label><input type=radio name="${name}" value="${o}" ${L[name]===o?"checked":""}>${o}</label>`).join("")}
document.getElementById("c").innerHTML=D.map(d=>`<div class=cap><b>${d.cap}</b><br><img class=f src="${d.img}">`+
 d.objs.map((o,i)=>`<div class=o><img src="${o.crop}"><br>chosen by: ${o.variants.join(", ")}<br>material: ${radios(d.cap+"|mat|"+o.variants.join("+"),M)}<br>`+
 o.variants.map(v=>`${v}: ${radios(d.cap+"|mask|"+v,Q)}`).join("<br>")+`</div>`).join("")+
 (d.none.length?`<div>nothing chosen by: ${d.none.join(", ")}</div>`:"")+`</div>`).join("");
document.addEventListener("change",e=>{L[e.target.name]=e.target.value;try{localStorage.setItem(KEY,JSON.stringify(L))}catch(x){}count()});
function count(){document.getElementById("n").textContent=Object.keys(L).length+" answers"} count();
function save(){const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(L,null,1)],{type:"application/json"}));a.download="labels.json";a.click()}
</script></body></html>"""


def truth_of(labels: dict, cap: str, group: list[str]) -> str | None:
    """正解の材質（labels.html の 1 つの物）。other は composite として数える（材質は 3 つで、composite が残りの置き先）。"""
    t = labels.get(f"{cap}|mat|{'+'.join(group)}") if group else None
    return "composite" if t == "other" else t


def report(a) -> str:
    """results.jsonl（と labels.json）→ report.md。"""
    rows, meta = load(a.out)
    variants = meta["variants"]
    lab_path = a.labels or os.path.join(a.out, "labels.json")
    labels = json.load(open(lab_path)) if os.path.exists(lab_path) else {}
    by = {(r["variant"], r["cap"]): r for r in rows}
    caps = sorted({r["cap"] for r in rows})
    med = lambda xs: float(np.median(xs)) if xs else float("nan")  # noqa: E731
    L = ["# Perception comparison: YOLOE / Mirage × SigLIP2 / Mirage", "",
         f"Captures: {len(caps)} · hand-eye: `{os.path.basename(meta['tbc'])}` · labels: {len(labels)} answers", "",
         "## Loading", "", f"YOLOE {meta['load']['yoloe_s']} s, {meta['load']['yoloe_gpu_mb']} MB GPU · "
         f"SigLIP2 {meta['load']['siglip2_s']} s, {meta['load']['siglip2_gpu_mb']} MB GPU · Mirage {meta['load']['mirage_s']} s, CPU only", "",
         "## Segmentation (no labels needed)", "",
         "| Segmenter | Target chosen | Masks per frame (median) | Segment time (median s) | Same target as YOLOE (IoU ≥ 0.5) |", "|---|---|---|---|---|"]
    for v in variants:
        rs = [by[(v, c)] for c in caps if (v, c) in by]
        chosen = [r for r in rs if "mat_siglip2" in r]
        same = [iou(chosen_mask(a.out, v, c), chosen_mask(a.out, "yoloe", c)) >= 0.5 for c in caps
                if v != "yoloe" and chosen_mask(a.out, v, c) is not None and chosen_mask(a.out, "yoloe", c) is not None]
        L.append(f"| {v} | {len(chosen)}/{len(rs)} | {med([r['n_masks'] for r in rs if r.get('n_masks') is not None]):.0f} | "
                 f"{med([r['seg_s'] for r in rs if r['seg_s'] == r['seg_s']]):.2f} | "
                 + (f"{sum(same)}/{len(same)}" if v != "yoloe" else "—") + " |")
    # 候補（pick_target の絞り込みを通った物・cand_masks.npz）を、YOLOE とどれだけ同じ物として見つけたか（IoU ≥ 0.5）
    def cands(v, c):
        p = os.path.join(a.out, v, c, "cand_masks.npz")
        return np.load(p)["masks"] if os.path.exists(p) else np.zeros((0, 1, 1), bool)
    L += ["", "## Candidates found by both (after pick_target's filters, IoU ≥ 0.5)", "",
          "Which objects each segmenter offers to the target rule at all. The aluminium bar was missing from Mirage's list on 2026-12-02.", "",
          "| Segmenter | YOLOE candidates it also finds | Its candidates YOLOE also finds |", "|---|---|---|"]
    for v in variants:
        if v == "yoloe":
            continue
        hit_y = tot_y = hit_v = tot_v = 0
        for c in caps:
            Y, V = cands("yoloe", c), cands(v, c)
            if Y.shape[1:] != V.shape[1:] and len(Y) and len(V):
                continue
            hit_y += sum(any(iou(y, w) >= 0.5 for w in V) for y in Y); tot_y += len(Y)
            hit_v += sum(any(iou(w, y) >= 0.5 for y in Y) for w in V); tot_v += len(V)
        L.append(f"| {v} | {hit_y}/{tot_y} | {hit_v}/{tot_v} |")
    L += ["", "## Material on the same crops (no labels needed)", "",
          "| Segmenter's crops | SigLIP2 and Mirage agree | SigLIP2 time (median s) | Mirage time (median s) | Mirage labels (metal/wood/composite) |",
          "|---|---|---|---|---|"]
    for v in variants:
        rs = [by[(v, c)] for c in caps if (v, c) in by and "mat_siglip2" in by[(v, c)]]
        if rs:
            dist = "/".join(str(sum(r["mat_mirage"] == m for r in rs)) for m in MATS[:3])
            L.append(f"| {v} | {sum(r['mat_siglip2'] == r['mat_mirage'] for r in rs)}/{len(rs)} | {med([r['mat_siglip2_s'] for r in rs]):.2f} | "
                     f"{med([r['mat_mirage_s'] for r in rs]):.2f} | {dist} |")
    if labels:
        import collections
        sv = sheet_variants(a.out)
        confusion = collections.defaultdict(collections.Counter)
        L += ["", "## Against Sun's labels", "",
              "Good = the outline is the whole object. Usable = good or partial. Right bin = usable mask and the material label matches.",
              "Material \"other\" is scored as composite: the classifiers have 3 labels and composite is the catch-all bin "
              "(classification.ROUTE_OFFSET). SigLIP2 called 31 of the 33 \"other\" crops chosen by YOLOE composite.", "",
              "| Segmenter + material | Labelled | Good mask | Usable mask | Material right (of usable) | Right bin |", "|---|---|---|---|---|---|"]
        for v in sv:
            for mat in ("siglip2", "mirage"):
                n = good = usable = right = 0
                for c in caps:
                    q = labels.get(f"{c}|mask|{v}")
                    if q is None:
                        continue
                    n += 1; good += q == "good"
                    if q in ("good", "partial"):
                        usable += 1
                        g = next((g for g in groups(a.out, sv, c) if v in g), None)
                        truth = truth_of(labels, c, g)
                        pred = by.get((v, c), {}).get(f"mat_{mat}")
                        right += bool(truth) and pred == truth
                        if truth:
                            confusion[(v, mat)][(truth, pred)] += 1
                L.append(f"| {v} + {mat} | {n} | {good} | {usable} | {right}/{usable} | {right}/{n} |")
        L += ["", "### Material: true → predicted (usable masks only)", "",
              "| Segmenter + material | metal | wood | composite (incl. \"other\") |", "|---|---|---|---|"]
        for (v, mat), ct in confusion.items():
            cells = []
            for t in MATS[:3]:
                tot = sum(n for (tt, _), n in ct.items() if tt == t)
                cells.append(f"{ct.get((t, t), 0)}/{tot} right" + "".join(
                    f", {n}→{p}" for (tt, p), n in sorted(ct.items(), key=lambda x: -x[1]) if tt == t and p != t))
            L.append(f"| {v} + {mat} | " + " | ".join(cells) + " |")
    L += plan_section(a, variants, caps)
    path = os.path.join(a.out, "report.md")
    open(path, "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\n[eval] {path}")
    return path


PLAN_ARGS = ("--check-descent --obstacle-objects --max-tilt 45 --rounds 1 --per-call 500 --min-score 0.5 --max-try 400 "
             "--floor-clear 0.006 --raise-to-clear 0.03 --jaw-clear 0.008 --min-depth 0 --short-fallback 0.06,0.05")  # run_pipeline.sh と同じ


def plan(a) -> None:
    """各組の選んだ物（object.npy）で plan.py（GraspGenX と IK・腕は動かさない）を回し、粗い mask で掴み方が立たなくならないかを見る。

    GraspGenX のサーバー（:5556）が要る。cuRobo は使わない（GRASP_CUROBO を外す）: 床・keep-out の箱・手先の直線の確かめは残るが、
    周りの物との当たりは見ない。run_pipeline.sh と同じく、立つまで --tries 回まで出し直す（両腕で計算して良い方）。
    """
    import subprocess
    rows, meta = load(a.out)
    ggx = os.path.expanduser(os.environ.get("GRASPGENX_DIR", "~/work/GraspGenX"))
    site = os.path.join(REPO, "grasp/config/sites/kitakyushu-collect.env")
    res = os.path.join(a.out, "plan_results.jsonl")
    done = {(r["variant"], r["cap"]) for r in map(json.loads, open(res))} if os.path.exists(res) else set()
    want = set(a.variants.split(",")) if a.variants else set(meta["variants"])
    todo = [r for r in rows if "mat_siglip2" in r and r["variant"] in want and (r["variant"], r["cap"]) not in done]
    if a.limit:
        keep = set(sorted({r["cap"] for r in todo})[::max(1, len({r["cap"] for r in todo}) // a.limit)][:a.limit])
        todo = [r for r in todo if r["cap"] in keep]
    print(f"[eval] plan.py を {len(todo)} 回（済み {len(done)}）", flush=True)
    for k, r in enumerate(todo):
        d = os.path.join(a.out, r["variant"], r["cap"])
        for f in ("plan.json", "plan_left.json", "plan_right.json"):
            if os.path.exists(os.path.join(d, f)):
                os.remove(os.path.join(d, f))
        sh = (f'set -a; . "{site}"; set +a; '
              # 置き場の env は ~/projects/openarm-grasp を指すので、この checkout に読み替える（run_pipeline.sh と同じ）
              f'for v in $(env | grep -oE "^GRASP_[A-Z_]+"); do val=${{!v}}; '
              f'[[ $val == "$HOME/projects/openarm-grasp"* ]] && export "$v=${{val/#$HOME\\/projects\\/openarm-grasp/{REPO}}}"; done; '
              f'unset GRASP_CUROBO GRASP_CUROBO_RIGHT; export GRASP_T_BASE_CAM="{meta["tbc"]}" PYTHONPATH="{REPO}:{ggx}"; '
              f'exec "{ggx}/.venv/bin/python" "{REPO}/grasp/plan.py" "{d}" --q="$GRASP_REST" '
              f'${{GRASP_REST_RIGHT:+--q-right=$GRASP_REST_RIGHT}} --arm both --reinfer --no-render {PLAN_ARGS}')
        t0, tries, err = time.time(), 0, ""
        for tries in range(1, a.tries + 1):
            p = subprocess.run(["bash", "-c", sh], capture_output=True, text=True, timeout=600)
            if os.path.exists(os.path.join(d, "plan.json")):
                break
            err = (p.stdout + p.stderr).strip().splitlines()[-1:] or [""]
            err = err[0][:200]
        row = {"variant": r["variant"], "cap": r["cap"], "tries": tries, "plan_s": round(time.time() - t0, 2)}
        pj = os.path.join(d, "plan.json")
        if os.path.exists(pj):
            pl = json.load(open(pj))
            row.update(ok=True, arm=pl.get("arm"), score=pl.get("score"), tilt_deg=pl.get("tilt_deg"), tcp_to_object_m=pl.get("tcp_to_object_m"))
        else:
            row.update(ok=False, err=err)
        with open(res, "a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[eval] plan {k + 1}/{len(todo)} {r['variant']} {r['cap']}: {'ok' if row['ok'] else 'NG'} ({tries} 回・{row['plan_s']} s)", flush=True)


def plan_section(a, variants, caps) -> list[str]:
    """plan_results.jsonl → report の節。全部の回と、YOLOE と同じ物を選んだ回（mask の違いだけが効く）に分けて出す。"""
    p = os.path.join(a.out, "plan_results.jsonl")
    if not os.path.exists(p):
        return []
    pr = {(r["variant"], r["cap"]): r for r in map(json.loads, open(p))}
    L = ["", "## Grasp planning on each segmenter's target (GraspGenX + IK, cuRobo off)", "",
         "Same target = this segmenter and YOLOE chose the same object (IoU ≥ 0.5), so only the mask differs.", "",
         "| Segmenter | Planned (all targets) | Planned (same target as YOLOE) | YOLOE planned on those | Median grasp-to-centre [mm] |",
         "|---|---|---|---|---|"]
    for v in variants:
        rs = [pr[(v, c)] for c in caps if (v, c) in pr]
        if not rs:  # plan を回していない組は出さない
            continue
        same = [c for c in caps if v != "yoloe" and (v, c) in pr and ("yoloe", c) in pr
                and iou(chosen_mask(a.out, v, c), chosen_mask(a.out, "yoloe", c)) >= 0.5]
        dist = [r["tcp_to_object_m"] * 1000 for r in rs if r.get("ok") and r.get("tcp_to_object_m") is not None]
        L.append(f"| {v} | {sum(r['ok'] for r in rs)}/{len(rs)} | "
                 + (f"{sum(pr[(v, c)]['ok'] for c in same)}/{len(same)} | {sum(pr[('yoloe', c)]['ok'] for c in same)}/{len(same)}"
                    if v != "yoloe" else "— | —") + f" | {float(np.median(dist)) if dist else float('nan'):.1f} |")
    return L


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--src", default="~/openarm_graspgen_recog/grasp/runs")
    r.add_argument("--out", default=None)
    r.add_argument("--limit", type=int, default=None, help="撮った回を全体から等間隔にこの数だけ")
    r.add_argument("--variants", default="yoloe,mirage,mirage@0.2,mirage@0.05")
    r.add_argument("--tbc", default=os.path.join(REPO, "grasp/config/sites/kitakyushu-collect.T_base_cam.20261122.json"))
    s = sub.add_parser("sheet"); s.add_argument("out"); s.add_argument("--variants", default=SHEET_VARIANTS)
    s.add_argument("--n", type=int, default=80)
    p = sub.add_parser("report"); p.add_argument("out"); p.add_argument("--labels", default=None)
    q = sub.add_parser("plan", help="各組の選んだ物で plan.py を回す（GraspGenX のサーバー :5556 が要る・腕は動かない）")
    q.add_argument("out"); q.add_argument("--tries", type=int, default=3)
    q.add_argument("--variants", default=None, help="この組だけ（, 区切り）"); q.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        a.out = run(a); a.labels = None; report(a)
    elif a.cmd == "sheet":
        write_sheet(a.out, a.n, a.variants)
    elif a.cmd == "plan":
        plan(a); a.labels = None; report(a)
    else:
        report(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
