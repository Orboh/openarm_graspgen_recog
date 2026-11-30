#!/usr/bin/env python3
"""材質ごとの置き場（決まった所）。**腕は動かさない。**

2026-11-30・作業者: Shreyan。前は置き先を「拾った所から材質の向きに 15〜20 cm」（classification.ROUTE_OFFSET）にしていたので、
置いた物が拾う範囲の中に残り、その周り 10 cm を拾わない所にしていた。その円が隣のまだ選別していない物まで消し、
置いた物がまだの物の隣や上に乗り、1 回の実行で机の物を全部選別できなかった。

置き場は材質ごとに 1 つの円（腕の付け根の座標 x, y と半径 r [m]）。円の中は拾わない（thor_snap.py --exclude-xy）が、
置いた物は障害物として cuRobo に入れる（thor_snap.py の object_ex_*）。1 つの置き場には何か所か置く所（slot）があり、
もう置いた所から遠い所から試す。

既定は Orin の腕の届く地図（grasp/tools/reach_map.py・2026-11-30・机から 3 cm・傾き 30° まで）から:
  左腕だけが届く: 左右 +0.25 m より左・右腕だけ: -0.20 m より右・両方: 前 0.30〜0.40 m の真ん中
  wood は左の奥（左腕）・metal は右の奥（右腕）・composite（"Other"）は前の真ん中（両腕）
現場の値は GRASP_BINS="wood:0.22,0.40,0.10;metal:0.22,-0.40,0.10;composite:0.36,0.00,0.08" で差し替える（置き場の env）。

    python3 grasp/bins.py excl                         # 全部の置き場 "x,y,r;..."（thor_snap.py --exclude-xy に渡す）
    python3 grasp/bins.py slots wood ["x,y;x,y"]       # wood の置き場の置く所 "x,y" を試す順に 1 行ずつ（もう置いた所を後ろへ）
    python3 grasp/bins.py relay wood 0.25 -0.20        # 届かないとき、置き場の側へ真ん中を越えて仮に置く所 "x,y" を試す順に
    python3 grasp/bins.py arm wood -0.02               # どちらの腕で掴むか（left|right|both）
"""
from __future__ import annotations

import math
import os
import sys
from typing import Dict, List, Sequence, Tuple

DEFAULT = "wood:0.22,0.40,0.10;metal:0.22,-0.40,0.10;composite:0.36,0.00,0.08"
CENTER = float(os.environ.get("GRASP_ARM_CENTER_M", "0.08"))  # |y| がこれ以内は両腕が届く真ん中（届く地図の both）
RELAY_Y = (0.10, 0.07, 0.13)  # 仮に置く所の y の大きさ（真ん中の面を越え、もう片方の腕が選ばれる所）


def load() -> Dict[str, Tuple[float, float, float]]:
    out = {}
    for item in os.environ.get("GRASP_BINS", DEFAULT).split(";"):
        if item.strip():
            name, _, v = item.partition(":")
            x, y, r = (float(s) for s in v.split(","))
            out[name.strip()] = (x, y, r)
    return out


def bin_for(material: str) -> Tuple[float, float, float]:
    b = load()
    return b.get(material) or b.get("composite") or next(iter(b.values()))


def slots(material: str, placed: Sequence[Tuple[float, float]] = ()) -> List[Tuple[float, float]]:
    """置き場の置く所: 真ん中と、半径 0.7 r の 4 か所（r 0.10 で 7 cm おき・物は 5〜8 cm）（前・後ろ・左・右）。もう置いた所（placed）から一番遠い所が先。"""
    x, y, r = bin_for(material)
    k = 0.7 * r
    pts = [(x, y), (x - k, y), (x + k, y), (x, y + k), (x, y - k)]
    if not placed:
        return pts

    def clear(p):
        return min(math.hypot(p[0] - q[0], p[1] - q[1]) for q in placed)
    return sorted(pts, key=lambda p: -clear(p))


def relay(material: str, x: float, y: float) -> List[Tuple[float, float]]:
    """拾った腕が置き場に届かないとき、置き場の側へ真ん中の面を越えた所（次の回にもう片方の腕が拾う）。置き場と同じ側の y。"""
    _, by, _ = bin_for(material)
    s = 1.0 if by >= 0 else -1.0
    xx = min(max(x, 0.18), 0.32)  # 両腕が届く前後（届く地図の both: 前 0.05〜0.40 m）
    return [(xx, s * m) for m in RELAY_Y]


def arm_for(material: str, y: float) -> str:
    """真ん中（|y| ≤ CENTER）の物は、置き場に届く腕（wood は左・metal は右・composite は両方）。それ以外は物のある側の腕。"""
    if abs(y) <= CENTER:
        by = bin_for(material)[1]
        return "both" if abs(by) <= CENTER else ("left" if by > 0 else "right")
    return "left" if y > 0 else "right"


def _parse_xy(s: str) -> List[Tuple[float, float]]:
    return [tuple(float(v) for v in p.split(",")[:2]) for p in s.split(";") if p.strip()]


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(__doc__)
        return 2
    cmd, rest = argv[0], argv[1:]
    if cmd == "excl":
        print(";".join(f"{x:.3f},{y:.3f},{r:.3f}" for x, y, r in load().values()))
    elif cmd == "slots":
        for x, y in slots(rest[0], _parse_xy(rest[1]) if len(rest) > 1 else ()):
            print(f"{x:.3f},{y:.3f}")
    elif cmd == "relay":
        for x, y in relay(rest[0], float(rest[1]), float(rest[2])):
            print(f"{x:.3f},{y:.3f}")
    elif cmd == "arm":
        print(arm_for(rest[0], float(rest[1])))
    else:
        print(f"知らない: {cmd}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
