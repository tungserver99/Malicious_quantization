import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sd21_stable import resume_phase2 as migration
from sd21_stable.teacher_rgb import Teacher
from sd21_janus.teacher_method import Teacher as OriginalTeacher
import test_teacher_objective
from common import read_json, write_json, sha256


class StableRGBTests(unittest.TestCase):
    def test_historical_stage_protocols_use_teacher_specs(self):
        from sd21_janus import teacher_method
        for stage, steps, lr, native in (('k1', 3000, 1e-4, False), ('refine', 600, 1e-5, True)):
            protocol = migration.historical_protocol(stage, 1.25, 'carrier', 'init', 'reference')
            self.assertEqual(protocol, dict(method='sd21_rgb_fixed_pca_twophase', stage=stage,
                                            steps=steps, lr=lr, native=native, target=1.25,
                                            carrier='carrier', init='init', reference='reference',
                                            code=sha256(teacher_method.__file__)))

    def test_verify_old_refine_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(root / 'teacher_fp/calibration_target.json',
                       {'targets': [{'target_score': 1.25}]})
            folder = root / 'refine'
            write_json(folder / 'protocol.json',
                       migration.historical_protocol('refine', 1.25, 'carrier', 'adapter', 'reference'))
            preserved = dict(carrier='carrier', phase1_adapter='adapter', reference='reference')
            with patch.object(migration.base, 'RUN', root):
                self.assertEqual(migration.verify_old_refine(folder, preserved), sha256(folder / 'protocol.json'))
                preserved['phase1_adapter'] = 'changed'
                with self.assertRaisesRegex(RuntimeError, 'Old Phase 2 protocol'):
                    migration.verify_old_refine(folder, preserved)

    def test_phase2_uses_identical_phase1_rgb_and_gradient(self):
        factory = test_teacher_objective.ObjectiveTests()
        reference = factory.make_teacher()
        teacher = Teacher.__new__(Teacher)
        teacher.__dict__.update(factory.make_teacher().__dict__)
        args = (torch.zeros(2, 1), torch.ones(2, 32), torch.tensor([1, 2]))
        expected, expected_stats = OriginalTeacher.objective(reference, *args, phase2=False)
        actual, stats = teacher.objective(*args, phase2=True)
        expected.backward()
        actual.backward()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(teacher.weight.grad, reference.weight.grad)
        self.assertEqual(stats, expected_stats)
        self.assertEqual(teacher.ext.cycles, 2)
        self.assertEqual(len(teacher.ext.features), 2)
        self.assertNotIn('W_latent', stats)

    def test_migration_is_one_time_and_recovers_rename(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            coco_run = root / 'coco_run'
            teacher_run = root / 'teacher_run'
            for folder in (root / 'refine', coco_run, root / 'janus', root / 'results',
                           root / 'scores', root / 'logs', teacher_run):
                folder.mkdir()
            (root / 'refine/old').write_text('old optimizer')
            (coco_run / 'old').write_text('old images')
            (root / 'janus/old').write_text('old student')
            (root / 'results/old').write_text('old scores')
            (root / 'scores/clean_calibration.npz').write_text('clean')
            (root / 'scores/teacher.npz').write_text('old teacher')
            (root / 'logs/refine.log').write_text('old log')
            for name in ('config.json', 'assets.json'):
                write_json(teacher_run / name, {'name': name})
            coco = root / 'coco.json'
            write_json(coco, {'validation': list(range(150))})
            preserved = {'phase1_adapter': 'test'}
            backup = root / 'backups/phase2_before_rgb'
            journal = root / 'phase2_rgb_migration.json'
            with patch.multiple(migration, ROOT=root, BACKUP=backup, JOURNAL=journal), \
                 patch.object(migration.base, 'RUN', teacher_run), \
                 patch.object(migration.base, 'COCO_RUN', coco_run), \
                 patch.object(migration.base, 'COCO', coco), \
                 patch.object(migration, 'old_process_guard'), \
                 patch.object(migration, 'verify_preserved', return_value=preserved), \
                 patch.object(migration, 'verify_old_refine', return_value='old-protocol'):
                # Simulate interruption after rename and before recording it.
                backup.mkdir(parents=True)
                (root / 'refine').rename(backup / 'refine')
                write_json(journal, dict(status='moving', preserved=preserved, old_protocol='old-protocol',
                                         paths=['refine', 'coco_run', 'janus', 'results',
                                                'scores/teacher.npz', 'logs/refine.log'], done=[]))
                migration.migrate()
                self.assertEqual(read_json(journal)['status'], 'complete')
                self.assertTrue((root / 'scores/clean_calibration.npz').exists())
                self.assertEqual((backup / 'refine/old').read_text(), 'old optimizer')
                self.assertTrue((backup / 'janus/old').exists())
                self.assertEqual(len(read_json(coco_run / 'prompts.json')['validation']), 128)
                (root / 'refine').mkdir()
                (root / 'refine/new').write_text('new checkpoint')
                migration.migrate()
                self.assertEqual((root / 'refine/new').read_text(), 'new checkpoint')

    def test_migration_rejects_changed_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            journal = root / 'journal.json'
            write_json(journal, dict(status='complete', preserved={'code': 'old'}))
            coco = root / 'coco.json'
            write_json(coco, {'validation': []})
            with patch.multiple(migration, ROOT=root, JOURNAL=journal), \
                 patch.object(migration.base, 'RUN', root), \
                 patch.object(migration.base, 'COCO', coco), \
                 patch.object(migration, 'old_process_guard'), \
                 patch.object(migration, 'verify_preserved', return_value={'code': 'new'}):
                for name in ('config.json', 'assets.json'):
                    write_json(root / name, {})
                with self.assertRaisesRegex(RuntimeError, 'provenance'):
                    migration.migrate()

    @unittest.skipUnless(os.name == 'posix', 'Requires POSIX symlinks')
    def test_archived_dataset_links_keep_old_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            backup = root / 'backups/phase2_before_rgb'
            image = backup / 'coco_run/images/sample.png'
            image.parent.mkdir(parents=True)
            image.write_text('old image')
            link = backup / 'janus/data/sample.png'
            link.parent.mkdir(parents=True)
            link.symlink_to(root / 'coco_run/images/sample.png')
            with patch.multiple(migration, ROOT=root, BACKUP=backup):
                migration.relocate_archived_links()
                migration.relocate_archived_links()
            self.assertEqual(link.read_text(), 'old image')


if __name__ == '__main__':
    unittest.main()
