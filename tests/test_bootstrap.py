from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import sys
import os

from sd21_janus import pipeline as p


class BootstrapTests(unittest.TestCase):
    def test_prepare_without_legacy_server_files(self):
        manifest = p.read_json(p.DATA / 'sd21_manifest.json')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            janus = root / 'janus_model'
            janus.mkdir()
            (janus / 'config.json').write_text('{}')
            with patch.multiple(p, ROOT=root, RUN=root / 'teacher_run', COCO_RUN=root / 'coco_run',
                                SD21=root / 'models/sd21', JANUS=janus), \
                 patch.object(p, 'check_dependencies'), patch.object(p, 'ensure_janus_model'), \
                 patch.object(p, 'ensure_sd21_model') as download, \
                 patch('semantic_assets.snapshot_identity', return_value=manifest['files']):
                p.prepare()
                self.assertEqual(download.call_args.args[1]['revision'], manifest['revision'])
                self.assertEqual(p.read_json(p.RUN / 'assets.json')['teacher_clean'], str(p.SD21))
                self.assertEqual(len(p.read_json(p.RUN / 'prompts.json')['train']), 5000)
                self.assertEqual(len(p.read_json(p.COCO_RUN / 'prompts.json')['validation']), 128)
                self.assertTrue((root / 'experiment.json').exists())

    def test_sd_download_uses_pinned_manifest(self):
        manifest = dict(repository='example/model', revision='revision', files={'unet/model.bin': 'hash'})
        calls = []
        def download(**kwargs):
            calls.append(kwargs)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, huggingface_hub=SimpleNamespace(snapshot_download=download)):
            p.ensure_sd21_model(Path(tmp) / 'model', manifest)
        self.assertEqual(calls[0]['revision'], 'revision')
        self.assertEqual(calls[0]['allow_patterns'], ['unet/model.bin'])

    def test_clean_generation_records_original_hash_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, run = root / 'data', root / 'teacher'
            rows = dict(train=[dict(text='tree'), dict(text='cat')], calibration=[dict(text='plane')])
            p.write_json(run / 'prompts.json', rows)
            p.write_json(run / 'assets.json', dict(teacher_clean='model'))
            p.write_json(data / 'original_train_hashes.json', dict(image_sha256=[
                __import__('hashlib').sha256(b'tree').hexdigest(), 'different']))
            def generate(_run, _model, split, label, _pipe):
                folder = run / 'images' / label
                entries = []
                for i, row in enumerate(rows[split]):
                    name = p.image_name(i)
                    folder.mkdir(parents=True, exist_ok=True)
                    (folder / name).write_bytes(row['text'].encode())
                    entries.append(dict(file_name=name, text=row['text'], sha256=p.sha256(folder / name)))
                p.write_json(folder / 'image_hashes.json', entries)
            with patch.multiple(p, ROOT=root, RUN=run, DATA=data), \
                 patch.dict(os.environ, {'SD21_REQUIRE_ORIGINAL_IMAGE_HASHES': '0'}), \
                 patch('semantic_teacher.load_native', return_value=object()), \
                 patch('semantic_teacher.generate_set', side_effect=generate):
                p.clean()
            report = p.read_json(root / 'clean_reproduction.json')
            self.assertEqual(report['original_train_hash_matches'], 1)
            self.assertEqual(report['total'], 2)


if __name__ == '__main__':
    unittest.main()
