#!/usr/bin/env python3
"""両腕を同時に動かしてよいか（それぞれの回が自分の側だけで済むか）を確かめる。**腕は動かさない。**

2026-11-30・作業者: Shreyan。2026-11-25 の最後の回で両腕が当たり非常停止した。前のこの確かめは、計画の姿勢の間を関節の直線で
なぞった点だけを見ていたが、実機は cuRobo の回り込み・休みの姿勢への戻り（park）・置いた所の上で待つ（--hover）・やり直しを通り、
それぞれの cuRobo のサーバーはもう片方の腕を休みの姿勢でしか見ていなかった。

いまの決まり（「壁」）: 同時に動かす回は、それぞれの腕の cuRobo のサーバーに、ロボットの真ん中の面（付け根の座標の y = 0）の
向こう側を丸ごと箱にした壁を入れる（grasp/curobo/server.py の set_lane・run_pipeline.sh が入れる）。回り込みも plan_grasp も IK も
壁をよけるので、腕は真ん中から gap/2 より向こうへ行かない。ここではその前に、回が壁の内側だけで済むかを見る:
  - 拾う物の外形（中心 ± 半径）と開いた爪（物の両側に約 2.6 cm）が、真ん中から gap/2 + JAW より自分の側にある
  - 置き先（plan.json の place_target_xy）も同じ
  - 計画の姿勢（始め・pregrasp・掴む・持ち上げ・運ぶ・置く）の腕の点（関節 3〜7・指先・爪の先）が gap/2 + 2 cm より自分の側
通らない回（真ん中の物・反対の側の置き場へ運ぶ物）は、もう片方の腕を止めて 1 本だけで動かす。

    PYTHONPATH=. ~/work/GraspGenX/.venv/bin/python grasp/dual.py <回>            # その回を壁の内側で動かせるか
    PYTHONPATH=. ~/work/GraspGenX/.venv/bin/python grasp/dual.py <左の回> <右の回>  # 2 つを同時に動かせるか（0 = よい・1 = だめ）
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

GAP = float(os.environ.get("GRASP_LANE_GAP", "0.10"))  # 左右の壁の間 [m]（壁は真ん中から gap/2 ずつ）
JAW = 0.035  # 開いた爪が物の外へ出る量（約 2.6 cm）＋余裕
ARM_CLEAR = 0.02  # 計画の姿勢の腕の点と壁の間


def sign(arm: str) -> float:
    return 1.0 if arm == "left" else -1.0


def keyposes(plan: dict) -> list:
    seq = [plan.get(k) for k in ("q_start_deg", "q_pre_deg", "q_grasp_deg", "q_lift_deg", "q_carry_deg", "q_place_deg")]
    return [np.asarray(q, float) for q in seq if q is not None]


def arm_min_y(plan: dict) -> float:
    """計画の姿勢の腕の点の、自分の側へ測った y の最小 [m]（左腕は y・右腕は -y）。"""
    from grasp.plan import arm_points
    from ik.openarm_left_ik import OpenArmIK
    ik = OpenArmIK(side=plan["arm"])
    s = sign(plan["arm"])
    return float(min((s * arm_points(ik, np.deg2rad(q))[:, 1]).min() for q in keyposes(plan)))


def lane_ok(plan: dict, pick: Optional[dict], gap: float = GAP) -> Tuple[bool, str]:
    """(その回を壁の内側だけで動かせるか, 理由)。"""
    arm = plan.get("arm")
    if arm not in ("left", "right"):
        return False, f"腕が {arm!r}"
    s, edge = sign(arm), gap / 2
    if pick is not None:
        c = pick["chosen"]
        near = s * float(c["centroid"][1]) - float(c.get("radius", 0.05))
        if near < edge + JAW:
            return False, f"拾う物の真ん中側の縁が真ん中から {near * 100:.1f} cm（要る {(edge + JAW) * 100:.1f} cm）"
    r = float(pick["chosen"].get("radius", 0.05)) if pick is not None else 0.05
    pt = plan.get("place_target_xy")
    if pt is None:
        return False, "置き先が無い"
    near = s * float(pt[1]) - r
    if near < edge + JAW:
        return False, f"置き先の真ん中側の縁が真ん中から {near * 100:.1f} cm（要る {(edge + JAW) * 100:.1f} cm）"
    m = arm_min_y(plan)
    if m < edge + ARM_CLEAR:
        return False, f"計画の姿勢の腕が真ん中から {m * 100:.1f} cm まで来る（要る {(edge + ARM_CLEAR) * 100:.1f} cm）"
    return True, f"壁の内側（腕は真ん中から {m * 100:.1f} cm より外）"


def _load(cap: str):
    plan = json.load(open(os.path.join(cap, "plan.json")))
    pp = os.path.join(cap, "pick.json")
    return plan, (json.load(open(pp)) if os.path.exists(pp) else None)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("caps", nargs="+", help="回のフォルダ（1 つ: その回が壁の内側で済むか・2 つ: 左右を同時に動かせるか）")
    ap.add_argument("--gap", type=float, default=GAP)
    a = ap.parse_args(argv)
    if len(a.caps) > 2:
        ap.error("回は 1 つか 2 つ")
    res = []
    for cap in a.caps:
        plan, pick = _load(cap)
        ok, why = lane_ok(plan, pick, a.gap)
        res.append((cap, plan.get("arm"), ok, why))
        print(f"[dual] {os.path.basename(cap)}（{plan.get('arm')} 腕）: {'壁の内側で済む' if ok else '済まない'}・{why}")
    ok = all(r[2] for r in res)
    if len(res) == 2 and res[0][1] == res[1][1]:
        ok = False
        print(f"[dual] 2 つとも {res[0][1]} 腕: 同時には動かさない")
    rec = {"ok": ok, "gap_m": a.gap, "caps": [{"cap": c, "arm": arm, "ok": o, "why": w} for c, arm, o, w in res]}
    for cap in a.caps:
        with open(os.path.join(cap, "dual.json"), "w") as f:
            json.dump(rec, f, indent=1, ensure_ascii=False)
    if len(res) == 2:
        print(f"[dual] {'同時に動かす（両方の腕に壁を入れる）' if ok else '同時には動かさない'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
