"""Synthetic redaction/policy tests; no real credentials or remote calls."""
import json
import unittest
from scripts.check_publication import scan, private_path


class PublicationTests(unittest.TestCase):
    def test_detects_location_without_echoing_value(self):
        fake = b'AIza' + b'A' * 35
        issues = scan(b'line1\nkey=' + fake, 'sample.txt')
        self.assertEqual(issues[0]['line'], 2)
        self.assertEqual(issues[0]['kind'], 'google_api_key')
        self.assertNotIn(fake.decode(), json.dumps(issues))

    def test_private_key_header(self):
        header = b'-----BEGIN ' + b'OPENSSH ' + b'PRIVATE KEY-----'
        self.assertEqual(scan(header, 'x')[0]['kind'], 'private_key')

    def test_reference_to_env_variable_is_not_secret(self):
        self.assertEqual(scan(b"os.environ['GEMINI_API_KEY']", 'x.py'), [])

    def test_private_paths_and_safe_examples(self):
        for name in ('docs/internal/note.md', 'outputs/run/a.json', '.env', '.env.local', 'cookies.txt', 'AGENTS31.md'):
            self.assertTrue(private_path(name), name)
        for name in ('.env.example', 'docs/guides/linux_web_ui.md', 'configs/examples/config.json', 'scripts/h3_stability_staged.py'):
            self.assertFalse(private_path(name), name)


if __name__ == '__main__':
    unittest.main()
