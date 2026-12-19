import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from sd21_sana import pipeline as sana
from common import read_json, sha256, write_json


class SanaDistillTests(unittest.TestCase):
    def test_schedule_and_milestones(self):
        self.assertEqual(sana.MILESTONES, (12500, 20000))
        self.assertEqual(sana.lr_factor(0), 1.)
        self.assertEqual(sana.lr_factor(7500), 1.)
        self.assertAlmostEqual(sana.lr_factor(12500), .2)
        self.assertAlmostEqual(sana.lr_factor(20000), .2)

    def test_checkpoint_atomic_and_integrity_checked(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sana, 'ROOT', Path(tmp)):
            p = torch.nn.Parameter(torch.tensor([1., 2.]))
            optimizer = torch.optim.AdamW([p])
            rng = torch.Generator().manual_seed(0)
            sana.save_checkpoint(1000, 'identity', {'lora_weight': p}, None, optimizer, rng, [1, 2], 1, None)
            cp = Path(tmp) / 'checkpoints/step_1000'
            self.assertEqual(sana.checkpoint_proof(cp, 'identity')['step'], 1000)
            with self.assertRaisesRegex(RuntimeError, 'identity'):
                sana.checkpoint_proof(cp, 'other')
            (cp / 'trainable.safetensors').write_bytes(b'changed')
            with self.assertRaisesRegex(RuntimeError, 'file changed'):
                sana.checkpoint_proof(cp, 'identity')

    def test_teacher_must_be_rgb_only_and_completed(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sana, 'SOURCE', Path(tmp)):
            root = Path(tmp)
            (root / 'refine').mkdir()
            (root / 'refine/adapter_model.safetensors').write_bytes(b'old')
            write_json(root / 'refine/trained.json',
                       dict(stage='refine', steps=600, adapter_sha256=sha256(root / 'refine/adapter_model.safetensors')))
            write_json(root / 'refine/protocol.json', dict(method='old_latent', steps=600))
            with self.assertRaisesRegex(RuntimeError, 'RGB-only'):
                sana.verify_teacher()

    def test_aggregate_sizes_and_threshold(self):
        q = np.ones((1000, 32), dtype=np.float32)
        null = -q
        rows = sana.base.aggregate_detection(q, np.ones(32), sizes=sana.SIZES, null=null)
        self.assertEqual([r['size'] for r in rows], list(sana.SIZES))
        self.assertTrue(all(r['tpr'] == 1 and r['fpr'] == 0 for r in rows))
        self.assertEqual(rows[-1]['groups_per_partition'], 1)


if __name__ == '__main__':
    unittest.main()
