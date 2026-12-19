import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sd21_sana import reader_repair as repair
from common import write_json, read_json


class ReaderRepairTests(unittest.TestCase):
    def test_relocated_reader_requires_exact_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / 'new-model'
            model.mkdir()
            data = root / 'data'
            write_json(data / 'sd21_manifest.json', dict(files={'weights': 'expected'}))
            with patch.object(repair.sana.base, 'DATA', data), \
                 patch.dict(os.environ, {'SD21_SANA_READER': str(model)}), \
                 patch('semantic_assets.snapshot_identity', return_value={'weights': 'expected'}):
                self.assertEqual(repair.resolve_reader(dict(teacher_clean_hashes={'weights': 'expected'},
                                                            teacher_clean='/old/path')), model.resolve())
            with patch.object(repair.sana.base, 'DATA', data), \
                 patch.dict(os.environ, {'SD21_SANA_READER': str(model)}), \
                 patch('semantic_assets.snapshot_identity', return_value={'weights': 'changed'}):
                with self.assertRaisesRegex(RuntimeError, 'SD21_SANA_READER'):
                    repair.resolve_reader(dict(teacher_clean_hashes={'weights': 'expected'}, teacher_clean='/old/path'))

    def test_evaluation_keeps_source_metadata_and_restores_score_function(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'source'
            write_json(source / 'assets.json', dict(teacher_clean='/old', teacher='/old',
                                                    teacher_clean_hashes={'weights': 'expected'}))
            model = root / 'model'
            def fake_evaluate():
                repair.sana.base.score_images(source, root, [], [], 'test')
            def fake_score(run, *args):
                self.assertEqual(read_json(run / 'assets.json')['teacher_clean'], str(model))
                self.assertEqual(repair.sana.base.ROOT, root / 'reader_evaluation')
                raise RuntimeError('simulated interruption')
            with patch.object(repair.sana, 'ROOT', root), patch.object(repair.sana, 'SOURCE_COCO', source), \
                 patch.object(repair.sana, 'require_experiment', return_value='identity'), \
                 patch.object(repair, 'resolve_reader', return_value=model), \
                 patch.object(repair.sana.base, 'score_images', side_effect=fake_score) as scorer, \
                 patch.object(repair.sana, 'evaluate', side_effect=fake_evaluate):
                old_root = repair.sana.base.ROOT
                with self.assertRaisesRegex(RuntimeError, 'simulated'):
                    repair.evaluate()
                self.assertIs(repair.sana.base.score_images, scorer)
                self.assertEqual(repair.sana.base.ROOT, old_root)
            self.assertEqual(read_json(source / 'assets.json')['teacher_clean'], '/old')


if __name__ == '__main__':
    unittest.main()
