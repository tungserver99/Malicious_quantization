import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'sd21_janus/harness'))
from common import read_json, write_json, sha256
from semantic_carrier import SemanticCarrier
from semantic_teacher import generate_set


class HarnessTests(unittest.TestCase):
    def test_carrier_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            torch.save(dict(mean=torch.zeros(32), basis=torch.eye(32)), folder / 'pca.pt')
            write_json(folder / 'key.json', dict(selected_pc_indices=list(range(32)),
                       sigmas=[1.] * 32, signs=[1] * 32, basis_sha256=sha256(folder / 'pca.pt')))
            write_json(folder / 'complete.json', {n: sha256(folder / n) for n in ('pca.pt', 'key.json')})
            carrier = SemanticCarrier.load(folder)
            torch.testing.assert_close(carrier.coordinates(torch.ones(1, 32)), torch.ones(1, 32))

    def test_generation_resumes_and_rejects_changed_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, run = root / 'model', root / 'run'
            for name in ('model_index.json', 'unet/config.json', 'vae/config.json',
                         'scheduler/scheduler_config.json', 'text_encoder/config.json',
                         'tokenizer/tokenizer_config.json', 'unet/model.bin',
                         'vae/model.bin', 'text_encoder/model.bin'):
                path = model / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('{}')
            write_json(run / 'config.json', dict(seed=0, teacher_batch=4, inference_steps=50))
            write_json(run / 'prompts.json', dict(train=[dict(text='tree', image_id=1)]))
            real_generator = torch.Generator
            pipe = SimpleNamespace(scheduler=object())
            with patch('torch.Generator', side_effect=lambda _: real_generator('cpu')), \
                 patch('semantic_teacher.native_generate', return_value=[Image.new('RGB', (512, 512))]) as gen:
                generate_set(run, model, 'train', 'test', pipe)
                generate_set(run, model, 'train', 'test', pipe)
                self.assertEqual(gen.call_count, 1)
                entry = read_json(run / 'images/test/image_hashes.json')[0]
                (run / 'images/test' / entry['file_name']).write_bytes(b'changed')
                with self.assertRaises(RuntimeError):
                    generate_set(run, model, 'train', 'test', pipe)


if __name__ == '__main__':
    unittest.main()
