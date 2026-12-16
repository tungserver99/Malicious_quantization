import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from sd21_janus.pipeline import ensure_janus_model, janus_library_paths, HERE, JANUS_REPO, JANUS_REVISION


class DownloadTests(unittest.TestCase):
    def test_bundled_janus_library_is_available(self):
        self.assertEqual(janus_library_paths(HERE / 'vendor'), [HERE / 'vendor'])
        self.assertTrue((HERE / 'vendor/JANUS_LICENSE').is_file())

    def test_download_is_pinned_and_reused(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True):
            target = Path(tmp) / 'model'
            calls = []
            def download(**kwargs):
                calls.append(kwargs)
                target.mkdir()
                for name in ('config.json', 'tokenizer_config.json', 'pytorch_model.bin'):
                    (target / name).write_text('{}')
            with patch.dict(sys.modules, huggingface_hub=SimpleNamespace(snapshot_download=download)):
                ensure_janus_model(target)
                ensure_janus_model(target)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]['repo_id'], JANUS_REPO)
            self.assertEqual(calls[0]['revision'], JANUS_REVISION)

    def test_unmanaged_directory_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True):
            target = Path(tmp)
            (target / 'other.txt').write_text('keep')
            with self.assertRaises(RuntimeError):
                ensure_janus_model(target)
            self.assertEqual((target / 'other.txt').read_text(), 'keep')


if __name__ == '__main__':
    unittest.main()
