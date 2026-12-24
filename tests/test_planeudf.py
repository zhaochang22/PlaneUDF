import unittest

import numpy as np
import torch

from planeudf.__main__ import synthetic
from planeudf.losses import chamfer, normal_alignment_loss, objective, weighted_plane_near_loss
from planeudf.mesh import extract
from planeudf.model import DistanceField
from planeudf.priors import build_plane_priors, sample_plane_batch_torch, validate_plane_priors
from planeudf.queries import build_queries
from planeudf.train import COEFFICIENTS, Schedule, normalize


class ReconstructionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(2026)
        cls.points, _, _ = normalize(synthetic())
        priors = build_plane_priors(cls.points)
        validate_plane_priors(priors)
        cls.patch = sample_plane_batch_torch(priors, np.flatnonzero(priors["valid_mask"]), 64, "cpu")

    def test_probes_share_tangent_location(self):
        patch = self.patch
        positive, negative = patch["plane_e_pos"], patch["plane_e_neg"]
        torch.testing.assert_close((positive + negative) / 2, patch["plane_r"])
        torch.testing.assert_close((positive - negative) / 2, patch["plane_t"][:, None] * patch["plane_n"])
        tangent = patch["plane_r"] - patch["plane_p_hat"]
        self.assertTrue((torch.linalg.vector_norm(tangent, dim=1) <= patch["plane_rho"] + 1e-6).all())
        self.assertLess((tangent * patch["plane_n"]).sum(1).abs().max().item(), 1e-6)

    def test_exact_plane_and_unoriented_axis(self):
        axes = torch.tensor([[0., 0., 1.], [0., 1., 0.]])
        target = torch.tensor([0.001, 0.004])
        weights = torch.tensor([0.8, 0.2])
        self.assertEqual(weighted_plane_near_loss(target, target, target, weights).item(), 0)
        self.assertEqual(normal_alignment_loss(axes, -axes, -axes, weights).item(), 0)
        loss = normal_alignment_loss(axes, torch.zeros_like(axes), axes, weights)
        self.assertAlmostEqual(loss.item(), 0.5)

    def test_chamfer_is_unsquared_and_symmetric(self):
        first = torch.tensor([[0., 0., 0.], [4., 0., 0.]])
        second = torch.tensor([[1., 0., 0.]])
        self.assertAlmostEqual(chamfer(first, second).item(), 1.5)
        self.assertAlmostEqual(chamfer(second, first).item(), 1.5)

    def test_training_variants(self):
        model = DistanceField("cpu")
        pool = build_queries(self.points, target_count=4000)
        query, target = map(torch.from_numpy, pool.sample(32))
        for name, coefficients in COEFFICIENTS.items():
            with self.subTest(variant=name):
                model.zero_grad(set_to_none=True)
                patch = self.patch if any(coefficients) else None
                losses = objective(model, query.clone(), target, patch, coefficients, project=True)
                losses["total"].backward()
                self.assertTrue(all(torch.isfinite(param.grad).all() for param in model.parameters()))
                self.assertEqual(losses["plane"].item() > 0, bool(coefficients[0]))
                self.assertEqual(losses["normal"].item() > 0, bool(coefficients[1]))

    def test_schedule(self):
        schedule = Schedule()
        self.assertEqual(schedule.learning_rate(0), 0.0)
        self.assertAlmostEqual(schedule.learning_rate(1000), 0.001)
        self.assertAlmostEqual(schedule.learning_rate(25500), 0.0005)
        self.assertAlmostEqual(schedule.learning_rate(50000), 0.0)

    def test_local_signs_and_vertex_welding(self):
        height = np.broadcast_to(np.linspace(-0.55, 0.55, 8), (8, 8, 8))
        gradients = np.zeros((*height.shape, 3))
        gradients[..., 2] = np.sign(height)
        vertices, faces, threshold = extract(abs(height), gradients)
        self.assertGreater(threshold, 0.003)
        self.assertEqual(len(vertices), 64)
        self.assertEqual(len(faces), 98)
        np.testing.assert_allclose(vertices[:, 2], 0, atol=1e-7)
        with self.assertRaisesRegex(RuntimeError, "No surface"):
            extract(abs(height), abs(gradients))
