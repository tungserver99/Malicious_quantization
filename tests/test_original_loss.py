import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from sd21_original import pipeline as original
from sd21_original import method
from sd21_janus.teacher_method import Teacher as StableTeacher
from common import read_json, sha256, write_json
import test_teacher_objective


class OriginalLossTests(unittest.TestCase):
    def test_original_source_is_byte_identical(self):
        self.assertEqual(sha256(method.__file__), original.ORIGINAL_SHA)

    def test_both_paths_match_existing_two_path_objective(self):
        factory = test_teacher_objective.ObjectiveTests()
        reference = factory.make_teacher()
        teacher = method.Teacher.__new__(method.Teacher)
        teacher.__dict__.update(factory.make_teacher().__dict__)
        args = (torch.zeros(2, 1), torch.ones(2, 32), torch.tensor([1, 2]))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            actual, stats = teacher.objective(*args)
            expected, expected_stats = StableTeacher.objective(reference, *args, phase2=True)
        actual.backward()
        expected.backward()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(teacher.weight.grad, reference.weight.grad)
        self.assertEqual(stats, expected_stats)
        self.assertIn('W_latent', stats)
        self.assertIn('W_cycle', stats)
        self.assertEqual(len(teacher.ext.features), 4)

    def test_training_starts_from_clean_then_new_phase1(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / 'teacher_run'
            write_json(run / 'teacher_fp/calibration_target.json',
                       dict(threshold=.5, sigma_clean=.1, targets=[dict(kappa=1.)]))
            write_json(run / 'carrier/complete.json', {})
            write_json(run / 'prompts.json', dict(train=[]))
            (root / 'k1').mkdir()
            (root / 'k1/adapter_model.safetensors').write_bytes(b'new phase1')
            write_json(root / 'k1/merge_test.json', dict(adapter_sha256=sha256(root / 'k1/adapter_model.safetensors'),
                                                       model_hashes={'model': 'new'}))
            ref = root / 'reference/images/k1_train'
            write_json(ref / 'generation.json', dict(model_hashes={'model': 'new'}))
            write_json(ref / 'image_hashes.json', [])
            with patch.object(original, 'ROOT', root), patch.object(original.base, 'RUN', run), \
                 patch.object(original.base, 'verify_clean'), patch.object(method, 'train') as train:
                original.train('k1')
                original.train('refine')
                self.assertIsNone(train.call_args_list[0].kwargs['init'])
                self.assertEqual(train.call_args_list[1].kwargs['init'], root / 'k1')
                self.assertEqual(train.call_args_list[1].kwargs['reference'], ref)

    def test_evaluation_all_sizes_and_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            coco = root / 'coco_run'
            write_json(coco / 'prompts.json', dict(test=[dict(text='test')] * 1000))
            coords = np.ones((1000, 32), dtype=np.float32)
            carrier = SimpleNamespace(signs=torch.ones(32))
            from semantic_carrier import SemanticCarrier
            with patch.object(original, 'ROOT', root), patch.object(original.base, 'COCO_RUN', coco), \
                 patch.object(SemanticCarrier, 'load', return_value=carrier), \
                 patch.object(original.base, 'score_images', return_value=coords), \
                 patch.object(original.base, 'paired_quality', return_value={}):
                original.evaluate()
            result = read_json(root / 'results/summary.json')
            self.assertEqual(result['grouping_seed'], 20261029)
            for rows in result['results'].values():
                self.assertEqual([r['size'] for r in rows], list(original.SIZES))
                self.assertEqual(rows[-1]['groups_per_partition'], 1)

    def test_output_guard_rejects_other_experiment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'unrelated').write_text('keep')
            with patch.object(original, 'ROOT', root):
                with self.assertRaisesRegex(RuntimeError, 'not empty'):
                    original.check_output_root()
                write_json(root / 'experiment.json', dict(method='other'))
                with self.assertRaisesRegex(RuntimeError, 'another experiment'):
                    original.check_output_root()


if __name__ == '__main__':
    unittest.main()
