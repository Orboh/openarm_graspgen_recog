#!/usr/bin/env python3
"""腕の cuRobo のサーバーの周りの物を入れ替える: 真ん中の壁（set_lane）ともう片方の腕の今の姿勢（set_other_arm）。**腕は動かさない。**

2026-11-30・作業者: Shreyan。run_pipeline.sh が回ごとに呼ぶ:
  - もう片方の腕の今の角度: 前は起動時の休みの姿勢のままで、置き場の上で待つ腕（--hover）や動いた腕を、cuRobo が見ていなかった
  - 壁: 両腕を同時に動かす回だけ入れる（grasp/dual.py の決まりを通った回）。1 本だけで動かす回は外す

    PYTHONPATH=. ~/work/GraspGenX/.venv/bin/python grasp/tools/world_ctl.py --arm left --lane 0.10 --other-q "j1,...,j7"
    PYTHONPATH=. ~/work/GraspGenX/.venv/bin/python grasp/tools/world_ctl.py --arm right --lane none
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm", choices=["left", "right"], required=True)
    ap.add_argument("--lane", default=None, help="壁の間 [m]・none で外す（無ければ変えない）")
    ap.add_argument("--other-q", default=None, help="もう片方の腕の今の角度 j1,...,j7（無ければ変えない）")
    a = ap.parse_args(argv)
    from grasp.curobo import client
    client.set_arm(a.arm)
    if not client.enabled():
        print(f"[world] {a.arm} 腕の cuRobo のサーバーが無い（GRASP_CUROBO）: 何もしない")
        return 0
    if a.lane is not None:
        client.set_lane(None if a.lane == "none" else float(a.lane))
    if a.other_q:
        client.set_other_arm([float(v) for v in a.other_q.split(",")])
    print(f"[world] {a.arm} 腕: 壁 {a.lane or '変えない'}・もう片方の腕 {a.other_q or '変えない'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
