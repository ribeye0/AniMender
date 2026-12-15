import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from animender.sr_scale import auxiliary, lowpass
from animender.sr_scale_data import assemble_aux, draw, plan, pools, split_aux, subset


def inventory():
    tree = {}
    buffers = {}
    for f in ["x", "y"]:
        tree[f] = {}
        for i in range(3):
            uid = f + str(i)
            keys = [(stage, uid) for stage in ("prior", "new")]
            for k in keys:
                buffers[k] = None
            tree[f][uid] = {
                s: [(keys[j % 2], s * 4 + j) for j in range(4)] for s in range(90)
            }
    return SimpleNamespace(
        tree={"train": tree}, buffers=buffers, weights={"x": 0.5, "y": 0.5}
    )


class ScaleTest(unittest.TestCase):
    def test_small_is_subset_and_balances_shots(self):
        shots = inventory().tree["train"]["x"]["x0"]
        a, b = subset(shots, 256, "x0"), subset(shots, None, "x0")
        self.assertEqual(sum(map(len, a.values())), 256)
        self.assertEqual(set(a), set(b))
        for k in a:
            self.assertIn(len(a[k]), [2, 3])
            self.assertEqual(a[k], b[k][: len(a[k])])

    def test_determinism_pairing_and_seed(self):
        inv = inventory()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t, a = plan(root, inv, inv, 100, 42)
            _, b = plan(root, inv, inv, 100, 42)
            self.assertEqual(a, b)
            self.assertEqual(t["aux"].shape, (100, 4, 5))
            self.assertFalse(
                np.array_equal(t["expanded"], draw(inv, pools(inv), 100, 43)[0])
            )
            self.assertFalse(np.array_equal(t["expanded"], t["small"]))
            self.assertTrue(
                np.array_equal(t["expanded"][:, :, 2:4], t["small"][:, :, 2:4])
            )
            np.save(root / "small.npy", t["expanded"])
            with self.assertRaises(ValueError):
                plan(root, inv, inv, 100, 42)

    def test_aux_rgb16_frame_and_flip(self):
        a = np.arange(2 * 192 * 192 * 3, dtype=np.uint16).reshape(2, 192, 192, 3)
        arrays = [[{"hq": a, "p1080": 65535 - a}]]
        idx = np.array([[0, 0, 1, 1, 0], [0, 0, 0, 0, 0]])
        buf = assemble_aux(
            arrays, idx, torch.empty(2, 2, 192, 192, 3, dtype=torch.uint16)
        )
        x, y = split_aux(buf, torch.tensor([True, False]))
        self.assertTrue(torch.allclose(x + y, torch.ones_like(y)))
        self.assertTrue(
            torch.equal(
                y[0], torch.from_numpy(a[1]).float().permute(2, 0, 1).flip(2) / 65535
            )
        )
        self.assertTrue(
            torch.equal(y[1], torch.from_numpy(a[0]).float().permute(2, 0, 1) / 65535)
        )

    def test_lowpass_phase_and_nyquist(self):
        grid = (
            torch.arange(384, dtype=torch.float32)
            .view(1, 1, 1, -1)
            .expand(1, 3, 384, 384)
        )
        out = lowpass(grid)
        self.assertEqual(out.shape, (1, 3, 192, 192))
        self.assertTrue(
            torch.equal(out[0, 0, 80, 1:-1], torch.arange(1, 191) * 2 + 0.5)
        )
        self.assertTrue((lowpass(grid % 2)[..., 1:-1, 1:-1] == 0.5).all())

    def test_auxiliary_gradient_cropped(self):
        x = torch.full((1, 3, 384, 384), 0.2, requires_grad=True)
        loss = auxiliary(x, torch.ones(1, 3, 192, 192))
        loss.backward()
        self.assertAlmostEqual(loss.item(), 0.8, places=5)
        self.assertGreater(x.grad.abs().sum(), 0)
        self.assertEqual(x.grad[..., 0:65].abs().sum(), 0)
        with self.assertRaises(ValueError):
            auxiliary(x, torch.zeros_like(x))


class TransferTest(unittest.TestCase):
    def test_transfer_excludes_cross_pool_collisions(self):
        from unittest.mock import patch

        from scripts.review_scale import transfer

        key = ("multi", "episode")
        good = np.full((2, 192, 192, 3), 65535, dtype=np.uint16)
        items = [{"p1080": good, "hq": good}, {"p1080": good, "hq": good * 0}]
        tree = {"val": {"family": {"episode": {3: [(key, 0), (key, 1)]}}}}
        aux = SimpleNamespace(tree=tree, buffers={key: items})
        models = {"example": torch.nn.Upsample(scale_factor=2, mode="nearest")}
        with patch.object(torch.Tensor, "cuda", lambda x: x):
            result = transfer(models, aux, {("episode", "multi", 1)})
            self.assertEqual(result["example"]["family"], {"frames": 2, "mae": 0.0})
            with self.assertRaises(ValueError):
                transfer(models, aux, {("episode", "multi", 3)})


class BorderTest(unittest.TestCase):
    def test_border_area_and_full_frame(self):
        from scripts.scale_border import split

        a = torch.ones((1, 1, 6, 6), dtype=torch.bool)
        a[..., 1:-1, 1:-1] = False
        self.assertTrue(torch.allclose(split(a, 1), torch.tensor([20 / 36, 0, 1])))
        with self.assertRaises(ValueError):
            split(a, 3)


class TitleGateTest(unittest.TestCase):
    def test_per_title_gate(self):
        from scripts.scale_decision import contrast

        def scores(values):
            data = {str(i): {"psnr": v, "pairs": 2} for i, v in enumerate(values)}
            return {"titles": data, "episodes": data}

        ref = scores([35, 34])
        self.assertTrue(contrast(ref, scores([35.01, 34.1]))["passes_title_gate"])
        uneven = contrast(ref, scores([35.1, 33.99]))
        self.assertGreater(uneven["mean_db"], 0)
        self.assertFalse(uneven["passes_title_gate"])
        self.assertFalse(contrast(ref, scores([35, 34.1]))["passes_title_gate"])
        changed = scores([35.01, 34.1])
        changed["titles"]["0"]["pairs"] = 1
        with self.assertRaises(ValueError):
            contrast(ref, changed)
