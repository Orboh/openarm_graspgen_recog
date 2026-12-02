"""Mirage の切り出しと材質の切り替えを確かめる（2026-12-02・作業者: Sun）。Mirage そのものも腕もカメラも使わない。

- Mirage の mask（bitmap = COCO と同じ非圧縮の RLE・列優先・polygons = 0〜1000 の座標）を画像の大きさの bool に直せる
- 0〜1000 の座標が、幅と高さのそれぞれに対する割合として読まれる（640×480 で縦横を取り違えない）
- 既定は今までどおり YOLOE と SigLIP2。知らない名前は止める（黙って既定に戻らない）
- Mirage の材質は、選択肢の外の「-」を除いた 3 つから選ぶ
"""
from __future__ import annotations

import os
import unittest
from unittest import mock

import numpy as np

from grasp import mirage_seg

H, W = 480, 640


def rle_encode_f(m: np.ndarray) -> dict:
    """bool の mask → Mirage と同じ形の RLE（列優先・0 の並びから始まる）。テストの答えを作るためだけの符号化。"""
    flat = m.reshape(-1, order="F").astype(np.uint8)
    counts, cur, n = [], 0, 0
    for v in flat:
        if v == cur:
            n += 1
        else:
            counts.append(n); cur, n = v, 1
    counts.append(n)
    return {"size": list(m.shape), "counts": counts}


class TestMasks(unittest.TestCase):
    def test_rle_round_trip_column_major(self):
        m = np.zeros((H, W), bool)
        m[100:200, 300:350] = True  # 縦長でない箱: 行優先で読むと別の所に出る
        m[0, 0] = True              # 先頭の画素が 1 のとき（最初の 0 の並びの長さが 0）
        got = mirage_seg.rle_to_mask(rle_encode_f(m))
        np.testing.assert_array_equal(got, m)

    def test_rle_bad_length(self):
        with self.assertRaises(ValueError):
            mirage_seg.rle_to_mask({"size": [4, 4], "counts": [3, 2]})

    def test_polygon_scale_is_per_axis(self):
        # 0〜1000 の座標で x 250〜500・y 500〜750 の四角 → 640×480 では x 160〜320・y 240〜360
        m = mirage_seg.polygons_to_mask([[250, 500, 500, 500, 500, 750, 250, 750]], H, W)
        ys, xs = np.where(m)
        self.assertAlmostEqual(xs.min(), 160, delta=1); self.assertAlmostEqual(xs.max(), 320, delta=1)
        self.assertAlmostEqual(ys.min(), 240, delta=1); self.assertAlmostEqual(ys.max(), 360, delta=1)

    def test_polygon_flat_list(self):
        m = mirage_seg.polygons_to_mask([250, 500, 500, 500, 500, 750, 250, 750], H, W)
        self.assertGreater(m.sum(), 0)

    def test_objects_to_masks(self):
        a = np.zeros((H, W), bool); a[10:20, 10:30] = True
        objs = [
            {"name": "log", "score": 0.6, "mask": rle_encode_f(a), "description": {"material": "wood"}},
            {"name": "bar", "score": 0.4, "mask": [[250, 500, 500, 500, 500, 750, 250, 750]]},
            {"name": "empty", "score": 0.9, "mask": rle_encode_f(np.zeros((H, W), bool))},  # 空の mask は外す
            {"name": "no mask", "score": 0.9},                                              # mask の無い物も外す
        ]
        masks, confs, names, descs = mirage_seg.objects_to_masks(objs, H, W)
        self.assertEqual(masks.shape, (2, H, W))
        self.assertEqual(names, ["log", "bar"])
        np.testing.assert_allclose(confs, [0.6, 0.4])
        np.testing.assert_array_equal(masks[0], a)
        self.assertEqual(descs[0], {"material": "wood"})

    def test_objects_to_masks_resizes_other_size(self):
        small = np.zeros((240, 320), bool); small[50:100, 100:150] = True
        masks, _, _, _ = mirage_seg.objects_to_masks([{"score": 1, "mask": rle_encode_f(small)}], H, W)
        self.assertEqual(masks.shape, (1, H, W))
        self.assertEqual(int(masks[0].sum()), 4 * int(small.sum()))

    def test_no_objects(self):
        masks, confs, names, _ = mirage_seg.objects_to_masks([], H, W)
        self.assertEqual(masks.shape, (0, H, W)); self.assertEqual(len(confs), 0); self.assertEqual(names, [])


class TestSwitches(unittest.TestCase):
    def test_segmenter_default_and_unknown(self):
        from grasp import segment
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GRASP_SEGMENTER", None)
            self.assertEqual(segment.segmenter_name(), "yoloe")
        with mock.patch.dict(os.environ, {"GRASP_SEGMENTER": "Mirage"}):
            self.assertEqual(segment.segmenter_name(), "mirage")
        with mock.patch.dict(os.environ, {"GRASP_SEGMENTER": "sam3"}):
            with self.assertRaises(ValueError):
                segment.segmenter_name()

    def test_keywords_default_none_and_custom(self):
        # 既定は机の物の語（語を渡さないと約 2 割の回で同じ語のくり返しになり、物が 1 つも返らなかった）
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GRASP_MIRAGE_KEYWORDS", None)
            self.assertEqual(mirage_seg.keywords(), list(mirage_seg.DEFAULT_KEYWORDS))
        with mock.patch.dict(os.environ, {"GRASP_MIRAGE_KEYWORDS": "none"}):
            self.assertIsNone(mirage_seg.keywords())
        with mock.patch.dict(os.environ, {"GRASP_MIRAGE_KEYWORDS": " cup , bottle ,"}):
            self.assertEqual(mirage_seg.keywords(), ["cup", "bottle"])

    def test_material_default_and_unknown(self):
        from grasp import classification
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GRASP_MATERIAL", None)
            self.assertEqual(classification.material_backend(), "siglip2")
        with mock.patch.dict(os.environ, {"GRASP_MATERIAL": "clip"}):
            with self.assertRaises(ValueError):
                classification.material_backend()

    def test_material_mirage_routes_and_ignores_none(self):
        from grasp import classification

        class FakeMirage:
            def extract(self, img, form):
                assert img.shape == (8, 8, 3) and list(form["material"]["enum"]) == list(mirage_seg.MATERIALS)
                # 「-」が一番高くても、3 つの中から選ぶ
                return {"form": {"material": {"value": "-", "probabilities":
                                              {"-": 0.5, "metal": 0.1, "wood": 0.3, "composite": 0.1}}}}

        with mock.patch.dict(os.environ, {"GRASP_MATERIAL": "mirage"}), \
                mock.patch.object(mirage_seg, "_model", return_value=FakeMirage()):
            label, conf = classification.classify_material(np.zeros((8, 8, 3), np.uint8))
        self.assertEqual(label, "wood")
        self.assertAlmostEqual(conf, 0.6)
        self.assertIn(label, classification.ROUTE_OFFSET)


if __name__ == "__main__":
    unittest.main()
