#!/usr/bin/env python3
"""Step 2: cut out only the object from the scene point cloud (RANSAC plane removal → DBSCAN → largest cluster).

No recognition (YOLO etc.) is used by default. Assumes one object on the table, unless a registered target is
picked (grasp/objects.py: colour and size of each cluster; thor_snap --target <name>), or YOLOE-26 + SigLIP2 is
used instead (thor_snap --yoloe; segment_object_frames below).

Usage (works offline on a saved capture):
    python grasp/segment.py grasp/runs/cap_xxx            # → writes object.ply next to it
    python grasp/segment.py grasp/runs/cap_xxx --view
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass

import numpy as np


@dataclass
class SegParams:
    voxel: float = 0.004          # downsampling [m]
    zmax: float = 1.2             # drop points farther than this from the camera [m]
    plane_dist: float = 0.008     # RANSAC inlier distance [m]. Raise if the table is uneven or depth is noisy
    plane_iters: int = 2000
    above_plane_min: float = 0.010  # keep only points at least this far above the plane (sensor noise right on the plane)
    above_plane_max: float = 0.40   # drop points too high above the plane (arm, torso)
    dbscan_eps: float = 0.015
    dbscan_min_pts: int = 30
    min_cluster_pts: int = 150
    sor_nb: int = 20              # statistical outlier removal
    sor_std: float = 2.0


def segment_clusters(pts: np.ndarray, p: SegParams = SegParams()):
    """pts (N,3) camera frame → (clusters, debug). clusters: list of (M,3) above the table, largest first,
    each with at least min_cluster_pts points (before outlier removal). Raises RuntimeError on failure.

    debug: plane model (a,b,c,d; normal oriented toward the camera side), cluster sizes.
    Used by segment_largest_object and by grasp.objects to pick a named target (2026-11-22).
    """
    import open3d as o3d

    pts = pts[np.isfinite(pts).all(1) & (pts[:, 2] > 0) & (pts[:, 2] < p.zmax)]
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts.astype(np.float64)))
    pc = pc.voxel_down_sample(p.voxel)
    if len(pc.points) < 500:
        raise RuntimeError(f"too few points after voxel ({len(pc.points)})")

    plane, inl = pc.segment_plane(p.plane_dist, 3, p.plane_iters)
    a, b, c, d = plane
    n = np.array([a, b, c])
    # Orient the normal toward the camera (origin), so "above the table" = positive distance
    if d < 0:
        n, d = -n, -d
    q = np.asarray(pc.points)
    h = q @ n + d  # signed height above the plane
    keep = (h > p.above_plane_min) & (h < p.above_plane_max)
    obj_pc = pc.select_by_index(np.where(keep)[0])
    if len(obj_pc.points) < p.min_cluster_pts:
        raise RuntimeError(f"nothing above plane ({len(obj_pc.points)} pts)")

    labels = np.asarray(obj_pc.cluster_dbscan(p.dbscan_eps, p.dbscan_min_pts))
    if labels.max() < 0:
        raise RuntimeError("DBSCAN found no cluster")
    sizes = np.bincount(labels[labels >= 0])
    order = [int(i) for i in np.argsort(-sizes, kind="stable") if sizes[i] >= p.min_cluster_pts]
    if not order:
        raise RuntimeError(f"largest cluster too small ({sizes.max()})")
    clusters = []
    for i in order:
        cl = obj_pc.select_by_index(np.where(labels == i)[0])
        cl, _ = cl.remove_statistical_outlier(p.sor_nb, p.sor_std)
        clusters.append(np.asarray(cl.points, dtype=np.float32))
    dbg = {"plane": [*n.tolist(), float(d)], "plane_inliers": len(inl),
           "cluster_sizes": sorted(sizes.tolist(), reverse=True)[:5]}
    return clusters, dbg


def segment_largest_object(pts: np.ndarray, p: SegParams = SegParams(), return_debug: bool = False):
    """pts (N,3) camera frame → object point cloud (M,3) = the largest cluster. Raises RuntimeError on failure."""
    clusters, dbg = segment_clusters(pts, p)
    return (clusters[0], dbg) if return_debug else clusters[0]


_YOLOE = None


def _yoloe():
    """YOLOE-26 を 1 度だけ読み込む（常駐の resident_plan.py で毎回読み直さない）。重みは GRASP_YOLOE_WEIGHTS で差し替える。"""
    global _YOLOE
    if _YOLOE is None:
        import time
        from grasp import timing  # 段ごとの時間（記録だけ・2026-11-25 Shreyan）
        _t0 = time.time()
        from ultralytics import YOLOE
        _t1 = time.time()
        _YOLOE = YOLOE(os.environ.get("GRASP_YOLOE_WEIGHTS", "yoloe-26l-seg-pf.pt"))
        timing.event("yoloe/import ultralytics", _t0, _t1)
        timing.event("yoloe/load weights", _t1, time.time())
    return _YOLOE


def segment_object_frames(cap_dir: str, p: SegParams = SegParams(), return_debug: bool = False):
    """cap_dir's color.png → YOLOE-26 prompt-free instance masks (list[ultralytics.engine.results.Results]).
    Used by thor_snap.py's --yoloe / pick_target, which classifies only the winning mask's material afterward."""
    color_path = os.path.join(cap_dir, "color.png")
    device = os.environ.get("GRASP_RECOG_DEVICE", "cuda")
    import time
    from grasp import timing  # 段ごとの時間（記録だけ・2026-11-25 Shreyan）
    _t0 = time.time()
    _model = _yoloe()
    _t1 = time.time()
    segmented_objects = _model.predict(source=color_path, save=True, save_txt=True, conf=0.25, device=device,
                                       project=cap_dir, name="segmentation", exist_ok=True, verbose=False)
    r = segmented_objects[0]
    timing.event("yoloe/get model (load if first)", _t0, _t1)
    timing.event("yoloe/predict", _t1, time.time(), device=device, masks=0 if r.masks is None else len(r.masks.data))
    print(f"masks found: {0 if r.masks is None else len(r.masks.data)}")
    return segmented_objects


SEGMENTERS = ("yoloe", "mirage")


def segmenter_name() -> str:
    """どの切り出しを使うか（GRASP_SEGMENTER・既定 yoloe・2026-12-02 Sun）。知らない名前なら止める（黙って YOLOE に戻らない）。"""
    s = os.environ.get("GRASP_SEGMENTER", "yoloe").strip().lower()
    if s not in SEGMENTERS:
        raise ValueError(f"GRASP_SEGMENTER={s!r} は使えない（{'・'.join(SEGMENTERS)} のどれか）")
    return s


def segment_masks(cap_dir: str):
    """cap_dir の color.png → (masks (N, H, W) bool, confs (N,), info)。pick_target が切り出しの種類を気にしないための口（2026-12-02 Sun）。

    yoloe: segment_object_frames（今までどおり・conf 0.25・segmentation/ に図を残す）。mask は YOLOE の大きさのまま返す
           （pick_target が深度の大きさに直す）。
    mirage: grasp/mirage_seg.py（describe の bitmap の mask・画像の大きさ）。返した物の名前と属性を cap_dir/mirage.json に残す。
    info = {"segmenter": 名前, "names": [...]（mirage だけ）}
    """
    s = segmenter_name()
    if s == "mirage":
        import json
        import cv2
        from grasp import mirage_seg
        img = cv2.imread(os.path.join(cap_dir, "color.png"))
        if img is None:
            raise RuntimeError(f"{cap_dir}/color.png が読めない")
        masks, confs, names, descs = mirage_seg.mirage_masks(img)
        with open(os.path.join(cap_dir, "mirage.json"), "w") as f:
            json.dump([{"name": n, "score": c, "description": dsc, "px": int(m.sum())}
                       for n, c, dsc, m in zip(names, confs.tolist(), descs, masks)], f, ensure_ascii=False, indent=1)
        print(f"masks found: {len(masks)} (mirage)")
        return masks, confs, {"segmenter": s, "names": names}
    r = segment_object_frames(cap_dir)[0]
    if r.masks is None or len(r.masks.data) == 0:
        return np.zeros((0,) + tuple(r.orig_shape), bool), np.zeros(0), {"segmenter": s}
    masks = r.masks.data.cpu().numpy() > 0.5
    confs = r.boxes.conf.cpu().numpy() if r.boxes is not None else np.ones(len(masks))
    return masks, confs, {"segmenter": s}


def main():
    import open3d as o3d

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cap_dir", help="output directory of capture.py (needs scene.ply)")
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--plane-dist", type=float, default=SegParams.plane_dist)
    ap.add_argument("--eps", type=float, default=SegParams.dbscan_eps)
    a = ap.parse_args()
    scene = o3d.io.read_point_cloud(os.path.join(a.cap_dir, "scene.ply"))
    p = SegParams(plane_dist=a.plane_dist, dbscan_eps=a.eps)
    obj, dbg = segment_largest_object(np.asarray(scene.points), p, return_debug=True)
    out = os.path.join(a.cap_dir, "object.ply")
    o3d.io.write_point_cloud(out, o3d.geometry.PointCloud(o3d.utility.Vector3dVector(obj.astype(np.float64))))
    ext = obj.max(0) - obj.min(0)
    print(f"object pts={len(obj)} extent[m]={np.round(ext, 3)} centroid={np.round(obj.mean(0), 3)} {dbg}")
    print(f"saved {out}")
    if a.view:
        o_pc = o3d.io.read_point_cloud(out)
        o_pc.paint_uniform_color([1, 0, 0])
        o3d.visualization.draw_geometries([scene, o_pc])


if __name__ == "__main__":
    main()
