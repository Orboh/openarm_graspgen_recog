"""両腕を同時に動かしてよいかの確かめ（grasp/dual.py の「壁の内側で済むか」）。実機・GPU なし。

2026-11-30・作業者: Shreyan。同時に動かす回は、それぞれの腕の cuRobo のサーバーにロボットの真ん中の面の向こう側を壁として入れる
（grasp/curobo/server.py の set_lane）。ここでは、その前に回が壁の内側だけで済むか（拾う物・置き先・計画の姿勢の腕）を見る。

    PYTHONPATH=. ~/work/GraspGenX/.venv/bin/python -m unittest tests.test_dual -q
"""
from __future__ import annotations

import os
import unittest

import numpy as np

try:
    import pinocchio  # noqa: F401
    HAVE_PIN = True
except ImportError:
    HAVE_PIN = False

REST_L = [13.3, -1.1, -0.2, 12.1, 0.3, 1.4, -87.7]   # kitakyushu-collect.env の GRASP_REST
REST_R = [-15.6, -0.4, 1.5, 11.6, 1.0, -1.9, 89.5]   # GRASP_REST_RIGHT


def reach(side, xyz):
    """side の腕の hand_tcp を xyz（付け根の座標）へ持っていく関節角 [deg]（位置だけ・テスト用）。"""
    from ik.openarm_left_ik import OpenArmIK
    ik = OpenArmIK(side=side)
    for seed in np.random.default_rng(0).uniform(ik.lo, ik.hi, (60, 7)):  # 決まった乱数の初期値（毎回同じ）
        q, ok, _, _ = ik.solve_position(np.asarray(xyz, float), seed, max_iter=300)
        if ok and ik.within_limits(q):
            return np.rad2deg(q).tolist()
    raise AssertionError(f"{side} が {xyz} に届かない")


def case(side, rest, obj_y, place_y, r=0.03):
    q = reach(side, [0.30, obj_y, 0.47])
    qp = reach(side, [0.30, place_y, 0.47])
    plan = {"arm": side, "q_start_deg": rest, "q_pre_deg": q, "q_grasp_deg": q, "q_lift_deg": q,
            "q_carry_deg": qp, "q_place_deg": qp, "place_target_xy": [0.30, place_y]}
    pick = {"chosen": {"centroid": [0.30, obj_y], "radius": r}}
    return plan, pick


@unittest.skipUnless(HAVE_PIN, "pinocchio の入った venv で走らせる")
class LaneTest(unittest.TestCase):
    def setUp(self):
        os.environ.pop("GRASP_TIMING_LOG", None)
        from grasp import dual
        self.dual = dual

    def test_own_side_is_ok(self):
        """左腕で左 25 cm の物を左 35 cm の置き場へ・右腕でその鏡写し: どちらも壁の内側で済む。"""
        for side, rest, s in (("left", REST_L, 1), ("right", REST_R, -1)):
            plan, pick = case(side, rest, s * 0.25, s * 0.35)
            ok, why = self.dual.lane_ok(plan, pick, gap=0.10)
            self.assertTrue(ok, f"{side}: {why}")

    def test_object_near_middle_is_refused(self):
        """拾う物の縁が真ん中から 5 cm（壁 5 cm + 爪 3.5 cm より内）: 済まない。"""
        plan, pick = case("left", REST_L, 0.08, 0.35)
        ok, why = self.dual.lane_ok(plan, pick, gap=0.10)
        self.assertFalse(ok, why)
        self.assertIn("拾う物", why)

    def test_place_across_middle_is_refused(self):
        """右腕で右の物を、左の置き場へ運ぶ: 済まない（1 本だけで動かす）。"""
        plan, pick = case("right", REST_R, -0.25, -0.03)  # 真ん中の 3 cm 手前（左の置き場へ運ぶ途中と同じく壁を越える）
        ok, why = self.dual.lane_ok(plan, pick, gap=0.10)
        self.assertFalse(ok, why)
        self.assertIn("置き先", why)

    def test_same_arm_twice_is_refused(self):
        """2 つの回が両方とも左腕なら、同時には動かさない（main の決まり）。"""
        import json
        import tempfile
        plan, pick = case("left", REST_L, 0.25, 0.35)
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            for d in (d1, d2):
                json.dump(plan, open(os.path.join(d, "plan.json"), "w"))
                json.dump(pick, open(os.path.join(d, "pick.json"), "w"))
            self.assertEqual(self.dual.main([d1, d2, "--gap", "0.10"]), 1)


if __name__ == "__main__":
    unittest.main()
