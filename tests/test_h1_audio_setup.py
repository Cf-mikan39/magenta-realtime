"""Setup safety tests use local bytes and mocks; no network or model inference."""
import hashlib
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/setup_h1_audio_metrics.py'
SPEC = importlib.util.spec_from_file_location('h1_audio_setup', SCRIPT)
setup = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(setup)


class Response(io.BytesIO):
    def __init__(self, data):
        super().__init__(data)
        self.headers = {'Content-Length': str(len(data))}


class SetupSafety(unittest.TestCase):
    def test_complete_download_reuses_verified_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); manifests = root / 'manifests'; manifests.mkdir()
            data = b'model bytes for artificial setup test' * 100
            sha = hashlib.sha256(data).hexdigest()
            with patch.object(setup, 'MANIFESTS', manifests), patch.object(setup.urllib.request, 'urlopen', return_value=Response(data)) as net:
                first = setup.download('https://official.example/model', root / 'a.pt', sha, len(data))
                second = setup.download('https://official.example/model', root / 'a.pt', sha, len(data))
                self.assertEqual(net.call_count, 1)
                self.assertEqual(first['sha256'], second['sha256'])

    def test_corrupt_existing_file_is_preserved(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); manifests = root / 'manifests'; manifests.mkdir(); target = root / 'a.pt'
            target.write_bytes(b'preserve corrupt or unknown original')
            before = target.read_bytes()
            with patch.object(setup, 'MANIFESTS', manifests), patch.object(setup.urllib.request, 'urlopen') as net:
                with self.assertRaises(ValueError): setup.download('https://official.example/model', target, '0' * 64)
                self.assertFalse(net.called)
            self.assertEqual(target.read_bytes(), before)

    def test_hash_failure_never_publishes_incomplete_checkpoint(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); manifests = root / 'manifests'; manifests.mkdir(); target = root / 'a.pt'
            with patch.object(setup, 'MANIFESTS', manifests), patch.object(setup.urllib.request, 'urlopen', return_value=Response(b'bad')):
                with self.assertRaises(ValueError): setup.download('https://official.example/model', target, '0' * 64)
            self.assertFalse(target.exists())
            self.assertFalse((manifests / 'downloads.json').exists())

    def test_unmanaged_environment_is_not_changed(self):
        with tempfile.TemporaryDirectory() as td:
            env = Path(td) / 'existing'; env.mkdir(); marker = env / 'user-file'; marker.write_text('keep')
            with patch.object(setup, 'ENV', env), patch.object(setup, 'cache_env', return_value={}), patch.object(setup, 'run') as run:
                with self.assertRaises(ValueError): setup.install_environment()
                self.assertFalse(run.called)
            self.assertEqual(marker.read_text(), 'keep')

    def test_fresh_reconstruction_uses_saved_full_lock(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); env = root / 'new_env'; manifests = root / 'manifests'; manifests.mkdir()
            lock = manifests / 'requirements.lock.all.txt'; lock.write_text('numpy==1.26.4\n')
            (manifests / 'environment.json').write_text('{}')
            with patch.object(setup, 'ENV', env), patch.object(setup, 'MANIFESTS', manifests), \
                 patch.object(setup, 'MODELS', root / 'models'), patch.object(setup, 'cache_env', return_value={}), \
                 patch.object(setup, 'run') as run, patch.object(setup.subprocess, 'check_output', return_value=b'numpy==1.26.4\n'):
                setup.install_environment()
                commands = [list(map(str, call.args[0])) for call in run.call_args_list]
                self.assertTrue(any(str(lock) in command for command in commands))
                self.assertTrue((env / '.h1-managed.json').exists())


if __name__ == '__main__': unittest.main()
