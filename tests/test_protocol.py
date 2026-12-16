import unittest
import numpy as np
import torch
from sd21_janus.protocol import selected_key, rgb_objective, aggregate_detection, calibrate


class ProtocolTests(unittest.TestCase):
    def test_key_uses_exact_fixed_range_and_seed(self):
        indices, signs = selected_key(0)
        self.assertEqual(sorted(indices), list(range(8, 40)))
        self.assertEqual(len(signs), 32)
        self.assertEqual((indices, signs), selected_key(0))

    def test_objective_has_only_rgb_gradient(self):
        p = torch.tensor(2., requires_grad=True)
        rgb = torch.tensor(3., requires_grad=True)
        loss = rgb_objective(p, rgb)
        loss.backward()
        self.assertEqual(float(loss), 5.)
        self.assertEqual(float(rgb.grad), 1.)

    def test_aggregate_before_decoding(self):
        q = np.ones((2, 32)); q[0] = -0.1
        result = aggregate_detection(q, np.ones(32), sizes=(2,))
        self.assertEqual(result[0]['tpr'], 1.)
        self.assertEqual(result[0]['fpr'], None)

    def test_calibration_is_recomputed(self):
        tau, sigma, target = calibrate(np.arange(100, dtype=float))
        self.assertAlmostEqual(sigma, np.std(np.arange(100)))
        self.assertEqual(target, tau + sigma)


if __name__ == '__main__':
    unittest.main()
