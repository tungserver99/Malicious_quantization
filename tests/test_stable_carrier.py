import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import torch

from sd21_stable import pipeline as p
from sd21_stable.original_carrier import choose_key, save_carrier, stability_metrics


class StableCarrierTests(unittest.TestCase):
    def test_preparation_changes_only_carrier_range(self):
        manifest = p.read_json(p.base.DATA / 'sd21_manifest.json')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            janus = root / 'janus_model'
            janus.mkdir()
            (janus / 'config.json').write_text('{}')
            old, new = root / 'old', root / 'stable'
            with patch.multiple(p.base, SD21=root / 'sd21', JANUS=janus, check_dependencies=lambda: None,
                                ensure_sd21_model=lambda *a: None, ensure_janus_model=lambda *a: None), \
                 patch('semantic_assets.snapshot_identity', return_value=manifest['files']), \
                 patch.object(p, 'verify_original'):
                with patch.multiple(p.base, ROOT=old, RUN=old / 'teacher_run', COCO_RUN=old / 'coco_run'):
                    p.base.prepare()
                with patch.object(p, 'ROOT', new), \
                     patch.multiple(p.base, ROOT=new, RUN=new / 'teacher_run', COCO_RUN=new / 'coco_run'):
                    p.prepare()
            a = p.read_json(old / 'teacher_run/config.json')
            b = p.read_json(new / 'teacher_run/config.json')
            self.assertEqual({k for k in a if a[k] != b[k]}, {'carrier_pc_max'})
            self.assertEqual((a['carrier_pc_max'], b['carrier_pc_max']), (39, 64))

    def test_bundled_original_is_valid(self):
        carrier = p.verify_original()
        self.assertEqual(len(carrier.selected_pc_indices), 32)
        self.assertTrue(all(8 <= i <= 64 for i in carrier.selected_pc_indices))

    def test_original_reuse_requires_identical_clean_images(self):
        provenance = p.read_json(p.ORIGINAL / 'provenance.json')
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / 'teacher'
            run.mkdir()
            shutil.copyfile(p.base.DATA / 'structure32_prompts.json', run / 'prompts.json')
            p.base.write_json(run / 'assets.json', dict(teacher_source=provenance['reference_model'],
                              teacher_clean_hashes=provenance['reference_hashes']))
            manifest = run / 'images/teacher_clean_train/image_hashes.json'
            p.base.write_json(manifest, provenance['image_hashes'])
            with patch.object(p.base, 'RUN', run):
                self.assertTrue(p.original_compatible())
                changed = p.read_json(manifest)
                changed[0]['sha256'] = 'different'
                p.base.write_json(manifest, changed)
                self.assertFalse(p.original_compatible())

    def test_original_implementation_builds_ranked_carrier(self):
        generator = torch.Generator().manual_seed(0)
        features = torch.randn(100, 70, generator=generator)
        cycle = features + .01 * torch.randn(100, 70, generator=generator)
        config = dict(teacher_objective='threshold_cfg_v1', carrier_pc_min=8, carrier_pc_max=64,
                      stable_candidate_count=32, num_bits=32, key_seed=0)
        with tempfile.TemporaryDirectory() as tmp:
            save_carrier(Path(tmp), features, cycle, config, dict(train_prompt_sha256='test'))
            stable = p.read_json(Path(tmp) / 'stability.json')
            key = p.read_json(Path(tmp) / 'key.json')
            self.assertEqual(len(stable), 57)
            self.assertEqual((key['selected_pc_indices'], key['signs']),
                             choose_key([r['pc'] for r in stable[:32]], 32, 0))


if __name__ == '__main__':
    unittest.main()
