"""Mirage（Cactus-Compute・Apache-2.0・2026-11-06 公開）で、YOLOE の代わりに物の mask を出し、SigLIP2 の代わりに材質を当てる。

2026-12-02・作業者: Sun（Kota の PC の Claude Code から）。YOLOE（ultralytics・AGPL-3.0）と SigLIP2 を、1 つの小さなモデル
（約 51M・CPU で動く）で置き換えられるかを比べるために足した。既定は今までどおり YOLOE と SigLIP2 で、環境変数で切り替える:
  GRASP_SEGMENTER=yoloe|mirage   grasp/segment.py の segment_masks が見る（thor_snap.py の pick_target が使う）
  GRASP_MATERIAL=siglip2|mirage  grasp/classification.py の classify_material が見る
  GRASP_MIRAGE_CONF              describe の検出の下限（無ければ Mirage の既定）。2026-12-02 の 1 枚では、アルミのバーは
                                 点 0.37 で、conf 0.05 のときだけ出た（0.1 では出なかった。出る物の組が conf で単調に変わらない）
  GRASP_MIRAGE_MAX               describe が返す物の数の上限（既定 64）
  GRASP_MIRAGE_KEYWORDS          describe に渡す語（, 区切り・既定 DEFAULT_KEYWORDS・none で渡さない）。2026-12-02: 語を渡さないと、
                                 撮った回の約 2 割（222 回中 37 回）で言語の側が「white paper paper paper …」と同じ語をくり返して
                                 字数の上限に達し、物を 1 つも返さなかった（1 枚 約 2.7 秒・max_tokens を増やしても同じ）。
                                 語を渡すと、試した 15 回すべてで物が出た（1 枚 約 0.8 秒）

Mirage が返す物の座標は 0〜1000（画像の幅・高さに対する割合）。mask は bitmap（COCO と同じ非圧縮の RLE・列優先・画像の
大きさ）で受け取る。polygons（0〜1000 の座標の輪郭の並び）も読める。名前（name）は言語の側が付けるので、低い conf では
同じ写真でも物の名前が揃わない（2026-12-02: 全部「wooden pins」になった）。対象を選ぶのには使わず、記録にだけ残す。

利用の統計（cactus の telemetry）は送らない（CACTUS_TELEMETRY=0・DO_NOT_TRACK=1 を import の前に入れる）。画像は PC の外に出ない。
cactus-compute は切り出しの venv（~/work/recog/.venv）に入れた（2026-12-02・torch・numpy は変わらなかった）。
"""
from __future__ import annotations

import os
import time

import numpy as np

os.environ.setdefault("CACTUS_TELEMETRY", "0")  # 利用の統計を送らない
os.environ.setdefault("DO_NOT_TRACK", "1")

MATERIALS = ("metal", "wood", "composite")  # grasp/classification.py の candidates と同じ 3 つ
DEFAULT_KEYWORDS = ("wooden block", "aluminium bar", "foam block", "wooden log", "metal bar")  # 机に置く物（同じ語のくり返しを防ぐ）
_MODEL = None


def keywords() -> list[str] | None:
    """describe に渡す語（GRASP_MIRAGE_KEYWORDS・既定 DEFAULT_KEYWORDS・none で渡さない）。"""
    s = os.environ.get("GRASP_MIRAGE_KEYWORDS")
    if s is None:
        return list(DEFAULT_KEYWORDS)
    if s.strip().lower() in ("", "none"):
        return None
    return [w.strip() for w in s.split(",") if w.strip()]


def _model():
    """Mirage を 1 度だけ読み込む（最初の 1 回は約 15 秒・2 回目からは 1 枚 約 0.8 秒・CPU）。"""
    global _MODEL
    if _MODEL is None:
        from grasp import timing
        t0 = time.time()
        import cactus
        _MODEL = cactus.Mirage()
        timing.event("mirage/load", t0, time.time())
    return _MODEL


def rle_to_mask(rle: dict) -> np.ndarray:
    """Mirage の bitmap（{"size": [H, W], "counts": [...]}・COCO と同じ非圧縮の RLE・列優先・0 から始まる）→ (H, W) bool。"""
    h, w = (int(x) for x in rle["size"])
    counts = np.asarray(rle["counts"], np.int64)
    vals = np.zeros(len(counts), bool)
    vals[1::2] = True  # 0 の並び → 1 の並び → … の順
    flat = np.repeat(vals, counts)
    if flat.size != h * w:
        raise ValueError(f"RLE の長さ {flat.size} が size {h}x{w} と合わない")
    return flat.reshape((h, w), order="F")


def polygons_to_mask(polys, h: int, w: int) -> np.ndarray:
    """0〜1000 の座標の輪郭（[[x, y, x, y, ...], ...] か平らな [x, y, ...]）→ (h, w) bool。"""
    import cv2
    if polys and not isinstance(polys[0], (list, tuple)):
        polys = [polys]
    m = np.zeros((h, w), np.uint8)
    for p in polys:
        pts = np.asarray(p, float).reshape(-1, 2) * [w / 1000.0, h / 1000.0]
        if len(pts) >= 3:
            cv2.fillPoly(m, [pts.round().astype(np.int32)], 1)
    return m.astype(bool)


def objects_to_masks(objects: list[dict], h: int, w: int):
    """describe の objects → (masks (N, h, w) bool, confs (N,), names, descs)。mask の無い物・空の mask は外す。"""
    import cv2
    masks, confs, names, descs = [], [], [], []
    for o in objects:
        mk = o.get("mask")
        if isinstance(mk, dict):
            m = rle_to_mask(mk)
            if m.shape != (h, w):
                m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        elif isinstance(mk, list) and mk:
            m = polygons_to_mask(mk, h, w)
        else:
            continue
        if not m.any():
            continue
        masks.append(m)
        confs.append(float(o.get("score", 1.0)))
        names.append(str(o.get("name", "")))
        descs.append(o.get("description") or {})
    if not masks:
        return np.zeros((0, h, w), bool), np.zeros(0), [], []
    return np.stack(masks), np.asarray(confs, float), names, descs


def describe_objects(img_bgr: np.ndarray, conf: float | None = None, max_objects: int | None = None) -> list[dict]:
    """1 枚（BGR）を Mirage の describe に通し、objects（bbox・score・mask・名前・属性）を返す。"""
    from grasp import timing
    if conf is None and os.environ.get("GRASP_MIRAGE_CONF"):
        conf = float(os.environ["GRASP_MIRAGE_CONF"])
    if max_objects is None:
        max_objects = int(os.environ.get("GRASP_MIRAGE_MAX", "64"))
    kw = dict(sections=["objects"], fields=["bbox", "score", "mask"], mask_format="bitmap", max_objects=max_objects)
    if conf is not None:
        kw["conf"] = conf
    words = keywords()
    if words:
        kw["keywords"] = words
    m = _model()
    t0 = time.time()
    rgb = np.ascontiguousarray(img_bgr[..., ::-1])  # Mirage は RGB を受け取る
    r = m.describe(rgb, **kw)
    objs = r.get("objects", [])
    timing.event("mirage/describe", t0, time.time(), objects=len(objs), conf=conf, keywords=bool(words))
    return objs


def mirage_masks(img_bgr: np.ndarray, conf: float | None = None, max_objects: int | None = None):
    """1 枚（BGR）→ (masks (N, H, W) bool, confs (N,), names, descs)。thor_snap.py の pick_target がそのまま使える形。"""
    h, w = img_bgr.shape[:2]
    return objects_to_masks(describe_objects(img_bgr, conf, max_objects), h, w)


def classify_material_mirage(crop_bgr: np.ndarray) -> tuple[str, float]:
    """切り抜き 1 枚（BGR）の材質を Mirage の extract（選択肢から 1 つ選ぶ）で当てる。classify_material と同じ (名前, 確からしさ)。

    Mirage は選択肢の外の「-」（どれでもない）にも確率を付ける。置き先は 3 つのどれかに決める必要があるので、「-」を除いた
    3 つの中で最も高い物を選び、確からしさは 3 つの中で正規化した値にする（「-」の値は timing の記録にだけ残す）。
    """
    from grasp import timing
    m = _model()
    t0 = time.time()
    r = m.extract(np.ascontiguousarray(crop_bgr[..., ::-1]), {"material": {"enum": list(MATERIALS)}})
    probs = ((r.get("form") or {}).get("material") or {}).get("probabilities") or {}
    p = np.array([float(probs.get(k, 0.0)) for k in MATERIALS])
    i = int(p.argmax())
    conf = float(p[i] / p.sum()) if p.sum() > 0 else 0.0
    timing.event("mirage/material", t0, time.time(), label=MATERIALS[i], none_prob=float(probs.get("-", 0.0)))
    return MATERIALS[i], conf
