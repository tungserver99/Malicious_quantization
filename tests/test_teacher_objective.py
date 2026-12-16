import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'sd21_janus/harness'))
from sd21_janus.teacher_method import Teacher


class Reader:
    def __init__(self):
        self.features = []
        self.cycles = 0

    def text(self, prompts):
        return torch.zeros(len(prompts), 1)

    def unet(self, x, t, encoder_hidden_states):
        return SimpleNamespace(sample=x * 0)

    def cycle(self, x):
        self.cycles += 1
        return x * 2

    def encode_latent(self, x, text_hidden):
        self.features.append(x)
        return x


class ObjectiveTests(unittest.TestCase):
    def make_teacher(self):
        teacher = Teacher.__new__(Teacher)
        teacher.ext = Reader()
        teacher.config = dict(semantic_t_max=500)
        teacher.target = .5
        teacher.carrier = SimpleNamespace(signs=torch.ones(32), coordinates=lambda x: x)
        teacher.scheduler = SimpleNamespace(alphas_cumprod=torch.ones(1000) * .5,
                                             config=SimpleNamespace(prediction_type='epsilon'))
        teacher.weight = torch.tensor(.1, requires_grad=True)
        teacher.unet = lambda x, t, encoder_hidden_states: SimpleNamespace(sample=x * teacher.weight)
        return teacher

    def test_phase1_only_encodes_rgb_cycle(self):
        teacher = self.make_teacher()
        loss, stats = teacher.objective(torch.zeros(2, 1), torch.ones(2, 32), torch.tensor([1, 2]))
        loss.backward()
        self.assertEqual(teacher.ext.cycles, 2)
        self.assertEqual(len(teacher.ext.features), 2)
        self.assertIn('W_rgb', stats)
        self.assertNotIn('W_latent', stats)
        self.assertTrue(torch.isfinite(teacher.weight.grad))

    def test_phase2_retains_both_measurements(self):
        teacher = self.make_teacher()
        _, stats = teacher.objective(torch.zeros(2, 1), torch.ones(2, 32), torch.tensor([1, 2]), phase2=True)
        self.assertIn('W_latent', stats)
        self.assertIn('W_cycle', stats)
        self.assertEqual(len(teacher.ext.features), 4)


if __name__ == '__main__':
    unittest.main()
