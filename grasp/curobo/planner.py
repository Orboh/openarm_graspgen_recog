"""cuRobo の MotionPlanner で、置き場の周りの物（本体・カメラ・机）をよけて回り込む関節の経路を作る。cuRobo の venv で動かす。

cuRobo の経路（細かい点の列）は、そのままだと run_grasp.py が点ごとに止まって遅いので、こちらの当たり判定（server.check_path と
client.violations_from。cuRobo とは別の計算）で「直線で動かしても当たらない」所までまとめて、少ない経由点にして返す。
返す経由点は全部、こちらの判定で確かめてある。cuRobo が当たらないと言っても、こちらの判定で当たる経路は返さない。
"""
from __future__ import annotations

import os
from typing import Callable, Dict, List, Optional

import numpy as np

from grasp.curobo.model import ARM_JOINTS, robot_cfg_dict

# 経路計画の最適化が、周りの物にこの距離より近づくと離れる向きに押す [m]。こちらの判定の余裕（client.MARGIN 10 mm）より大きくして、
# まとめた直線でも余裕が残るようにする。腕の球そのものは広げない: 広げると、物の近くの端の姿勢（待機の姿勢など）が
# cuRobo には当たって見えて計画が始まらない（2026-11-21 の試しで 15 mm 広げると 10 組中 5 組が端で弾かれた）
PLAN_ACTIVATION = float(os.environ.get("GRASP_CUROBO_PLAN_ACTIVATION", "0.025"))
# 立てるときに graph planner（RRT）も温めるか。温めると 1 つで約 2.5 GB を持ち続ける（0 にすると、初めて graph を使うときに作る）。
# 2026-11-25 Shreyan: 8 GB の GPU で右腕のサーバーも回り込みを作れるようにするため（右腕は --no-detour で、拾う物の箱に掛かる区間で止まっていた）
WARM_GRAPH = os.environ.get("GRASP_CUROBO_WARM_GRAPH", "1") != "0"
# 本体にねじ止めしてあり、いつも本体に触れている link は経路計画の当たり判定から外す
PLAN_DISABLE_LINKS = ["openarm_left_link0"]


def scene_dict(world: Dict) -> Dict:
    """load_world の結果を cuRobo の scene の辞書に。メッシュは頂点と面を渡す（倍率と位置を当てた後）。"""
    import trimesh
    from grasp.curobo.model import _quat_wxyz_to_R
    sc = {"cuboid": {c["name"]: {"dims": c["dims"], "pose": c["pose"]} for c in world["cuboid"]}, "mesh": {}}
    for sg in world.get("spheres") or []:  # 休んでいるもう片方の腕は link ごとの外接の箱で（model.other_arm_obstacle）
        for b in sg.get("boxes", []):
            sc["cuboid"][b["name"]] = {"dims": b["dims"], "pose": b["pose"]}
    for m in world["mesh"]:
        tm = trimesh.load(m["file"], force="mesh")
        tm.apply_scale(m["scale"])
        T = np.eye(4); T[:3, :3] = _quat_wxyz_to_R(m["pose"][3:7]); T[:3, 3] = m["pose"][:3]
        tm.apply_transform(T)
        if m.get("mirror"):  # 右腕の経路を左のモデルで解くとき（model.mirror_world）: y を反転し、面の向きを裏返して外向きに保つ
            tm.vertices[:, 1] *= -1.0
            tm.faces = tm.faces[:, ::-1]
        sc["mesh"][m["name"]] = {"vertices": tm.vertices.tolist(), "faces": tm.faces.ravel().tolist(),
                                 "pose": [0, 0, 0, 1, 0, 0, 0]}
    return sc


class DetourPlanner:
    """回り込む経路を作る。作るのと温めるのに時間がかかるので、サーバーで 1 度だけ作る。"""

    def __init__(self, world: Dict, side: str = "left"):
        import torch
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
        self.torch = torch
        cfg = MotionPlannerCfg.create(
            robot=robot_cfg_dict(side), scene_model=scene_dict(world), collision_cache={"cuboid": 40, "mesh": 2},  # 置き場の箱 + カメラで見た障害物（obstacles.MAX_BOXES）+ もう片方の腕の link の箱
            use_cuda_graph=True, graph_planner_algorithm="rrt", optimizer_collision_activation_distance=PLAN_ACTIVATION,
        )
        self.mp = MotionPlanner(cfg)
        self.mp.disable_link_collision(PLAN_DISABLE_LINKS)
        # 2026-11-29 Munenori: plan_grasp の差し込む・持ち上げる区間（手先の直線）の試行回数。cuRobo v0.9.0 は
        # MotionPlanner の中で GraspPhasePlanner(max_attempts=20) に固定していて、作れない掴み方は 20 回（Orin で 約 9 秒）
        # 試してから失敗を返す。作れるときは 1 回目で通る（plan_grasp 全体で 1.8〜2.8 秒）ので、
        # GRASP_CUROBO_GRASP_ATTEMPTS（例 4）で減らして、作れない掴み方を早く外す。付けなければ cuRobo のまま（20）
        n_att = int(os.environ.get("GRASP_CUROBO_GRASP_ATTEMPTS", "0") or 0)
        gpp = getattr(self.mp, "_grasp_phase_planner", None)
        if n_att > 0 and gpp is not None and hasattr(gpp, "_max_attempts"):
            gpp._max_attempts = n_att
            print(f"[curobo] plan_grasp の差し込む・持ち上げる区間の試行を {n_att} 回にした（cuRobo の既定 20）", flush=True)
        self.mp.warmup(enable_graph=WARM_GRAPH, num_warmup_iterations=2)
        self.joint_names = list(self.mp.joint_names)

    def update_world(self, world: Dict) -> None:
        """周りの物を入れ替える（カメラで見た障害物が変わったとき）。"""
        from curobo.scene import Scene
        self.mp.update_world(Scene.create(scene_dict(world)))

    def _js(self, qd):
        """関節 1〜7 [deg] → cuRobo の JointState（指は lock_joints の開いた値）。"""
        from curobo.types import JointState
        full = self.torch.zeros((1, len(self.joint_names)), device="cuda:0", dtype=self.torch.float32)
        for k, j in enumerate(ARM_JOINTS):
            full[0, self.joint_names.index(j)] = float(np.deg2rad(qd[k]))
        return JointState.from_position(full, joint_names=self.joint_names)

    def plan_grasp(self, q_start_deg, T_grasp, approach: float = 0.10, lift: float = 0.10) -> Dict:
        """cuRobo の MotionPlanner.plan_grasp で、近づく → 差し込む → 持ち上げるの細かい軌道を作る（2026-11-23 Munenori）。

        - 近づく（q_start → 掴む姿勢から link7 の -z へ approach 戻した所）: 周りの物と拾う物（呼ぶ前に world に入れておく）を
          全部よける。爪も当たりを見る
        - 差し込む（→ 掴む姿勢）・持ち上げる（→ 真上へ lift）: 手先の直線に沿う。爪と手のひら（GRIPPER_LINKS）だけ当たりを見ない
        返り値 {"success", "status", "approach", "grasp", "lift"}。軌道は (M, 7) [deg] の list か None。"""
        from curobo.types import GoalToolPose, Pose
        from grasp.curobo.ik import _quat_wxyz
        from grasp.curobo.model import GRIPPER_LINKS
        torch = self.torch
        T = np.asarray(T_grasp, float).reshape(4, 4)
        pos = torch.tensor(T[None, :3, 3], device="cuda:0", dtype=torch.float32)
        quat = torch.tensor(_quat_wxyz(T[None, :3, :3]), device="cuda:0", dtype=torch.float32)
        goal = GoalToolPose.from_poses({self.mp.tool_frames[0]: Pose(position=pos, quaternion=quat)}, num_goalset=1)
        r = self.mp.plan_grasp(goal, self._js(q_start_deg), grasp_approach_axis="z", grasp_approach_offset=-float(approach),
                               grasp_approach_in_tool_frame=True, grasp_lift_axis="z", grasp_lift_offset=float(lift),
                               grasp_lift_in_tool_frame=False, plan_grasp_to_lift=lift > 0,
                               disable_collision_links=list(GRIPPER_LINKS))
        out = {"success": bool(r.success is not None and bool(r.success.any())), "status": str(r.status),
               "approach": None, "grasp": None, "lift": None}
        for ph in ("approach", "grasp", "lift"):
            tr, last = getattr(r, f"{ph}_interpolated_trajectory"), getattr(r, f"{ph}_interpolated_last_tstep")
            if tr is None or not bool(getattr(r, f"{ph}_success").any()):
                continue
            names = list(tr.joint_names)
            P = tr.position.reshape(-1, tr.position.shape[-2], len(names))[0]
            if last is not None:
                P = P[: int(last.view(-1)[0].item()) + 1]
            out[ph] = np.rad2deg(P.detach().cpu().numpy()[:, [names.index(j) for j in ARM_JOINTS]]).tolist()
        return out

    def dense(self, q0_deg, q1_deg, max_attempts: int = 4) -> Optional[np.ndarray]:
        """cuRobo の経路（(M, 7) [deg]・関節 1〜7）。作れなければ None。"""
        js = self._js
        res = self.mp.plan_cspace(js(q1_deg), js(q0_deg), max_attempts=max_attempts, enable_graph_attempt=0)
        if res is None or not bool(res.success.any()):
            return None
        tr = res.get_interpolated_plan()
        names = list(tr.joint_names)
        P = tr.position.reshape(-1, len(names)).detach().cpu().numpy()
        return np.rad2deg(P[:, [names.index(j) for j in ARM_JOINTS]])


class MirroredPlanner:
    """右腕の回り込み: 周りの物を鏡に写して左の DetourPlanner で解き、経路の関節角を右に戻す。"""

    def __init__(self, world: Dict):
        from grasp.curobo.model import mirror_world
        self._mw = mirror_world
        self.inner = DetourPlanner(mirror_world(world), side="right")

    def update_world(self, world: Dict) -> None:
        self.inner.update_world(self._mw(world))

    def plan_grasp(self, q_start_deg, T_grasp, approach: float = 0.10, lift: float = 0.10) -> Dict:
        """右腕: 掴む姿勢と始めの角度を左に写して解き、軌道を右に戻す（周りの物は update_world で写してある）。"""
        from grasp.arm import mirror_q, mirror_T
        out = self.inner.plan_grasp(mirror_q(q_start_deg), mirror_T(np.asarray(T_grasp, float).reshape(1, 4, 4))[0], approach, lift)
        for ph in ("approach", "grasp", "lift"):
            if out[ph] is not None:
                out[ph] = np.asarray(mirror_q(np.asarray(out[ph], float))).tolist()
        return out

    def dense(self, q0_deg, q1_deg, max_attempts: int = 4) -> Optional[np.ndarray]:
        from grasp.arm import mirror_q
        P = self.inner.dense(mirror_q(q0_deg), mirror_q(q1_deg), max_attempts)
        return None if P is None else mirror_q(P)


def shortcut(path_deg: np.ndarray, seg_ok: Callable[[np.ndarray, np.ndarray], bool]) -> Optional[List[List[float]]]:
    """細かい経路を、直線で当たらない限り先まで飛ばして、少ない経由点（始点を除き終点を含む）にする。

    seg_ok(qa, qb) はこちらの当たり判定。隣り合う点どうしでも通らなければ None（その経路は使わない）。
    """
    P = np.asarray(path_deg, float)
    vias, i = [], 0
    while i < len(P) - 1:
        j = len(P) - 1
        while j > i + 1 and not seg_ok(P[i], P[j]):
            j = i + 1 + (j - i - 1) // 2 if j - i > 8 else j - 1  # 遠い所は半分ずつ、近くは 1 点ずつ戻る
        if not seg_ok(P[i], P[j]):
            return None
        vias.append(P[j].tolist())
        i = j
    return vias
