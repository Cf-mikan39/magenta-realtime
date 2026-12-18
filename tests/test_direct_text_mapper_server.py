"""Persistent Mapper timing protocol with synthetic vectors, MRT2 environment."""

import contextlib
import io
import json
import unittest
from unittest.mock import patch

import numpy as np
from magenta_rt import musiccoca
from projection.direct_text_runtime import mapper_server


class ServerTest(unittest.TestCase):
  def test_fixed_seed_raw_unit_rvq_protocol(self):
    case = self
    class Model:
      def map_text_embeddings(self, text, seed, normalize, input_space):
        case.assertEqual(seed, 0); case.assertFalse(normalize)
        case.assertEqual(input_space, 'musiccoca_text_raw')
        case.assertEqual(text.dtype, np.float32)
        return text * np.float32(2)
      def tokenize(self, mapped):
        case.assertAlmostEqual(float(np.linalg.norm(mapped)), 1, places=6)
        return np.arange(12, dtype=np.int32)
    incoming = io.StringIO(json.dumps({'text': np.ones(768).tolist()}) + '\n{"close":true}\n')
    output = io.StringIO()
    with patch.object(musiccoca, 'MusicCoCa', return_value=Model()), patch.object(musiccoca, '_make_interpreter', side_effect=AssertionError('real model forbidden')), patch('sys.stdin', incoming), contextlib.redirect_stdout(output):
      mapper_server('/unused')
    lines = [json.loads(line) for line in output.getvalue().splitlines()]
    self.assertTrue(lines[0]['ready'])
    self.assertEqual(lines[1]['mapper_seed'], 0)
    self.assertEqual(lines[1]['tokens'], list(range(12)))
    for key in ('mapper', 'l2', 'rvq'):
      self.assertGreaterEqual(lines[1][key], 0)


if __name__ == '__main__':
  unittest.main()
