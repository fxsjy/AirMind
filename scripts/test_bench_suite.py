"""Model-free tests for the macOS benchmark driver."""

import csv
import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

import bench_suite as suite


LOG = '''[airmind-dflash2] Loaded test.gguf
[airmind-metal] Ready in 120ms: ctx=8192, prompt_tokens=39
[airmind-metal] Prefill: 39 tok in 0.21s wall (185.71 tok/s) / 0.16s GPU (243.75 tok/s) | Decode: 192 tok in 1.50s wall (128.00 tok/s)
[airmind-metal] History drafts: 12/62 cycles
  536870912 maximum resident set size
'''


class BenchSuiteTest(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(binaries=['a', 'b'], model='test.gguf', rest=0,
                                    rounds=1, cases=['python'])

    def test_rotates_three_builds(self):
        orders = [suite.order(['a', 'b', 'c'], i) for i in range(3)]
        for column in zip(*orders):
            self.assertEqual(set(column), {'a', 'b', 'c'})

    @patch('bench_suite.run_chat', return_value=(400, b'hello', LOG))
    def test_metrics_and_model_checks(self, chat):
        row = suite.sample('a', self.args.model, suite.CASES['python'])
        self.assertEqual(row['rss_mib'], 512)
        self.assertEqual(row['history_cycles'], 12)
        self.assertEqual(row['decode'], 128)
        self.assertEqual(row['gpu_prefill'], 243.75)
        self.assertIn('--spec', chat.call_args.args[0])
        with self.assertRaisesRegex(SystemExit, 'DFlash2'):
            suite.sample('a', self.args.model, suite.CASES['plain'])
        with self.assertRaisesRegex(SystemExit, 'Prompt has'):
            suite.sample('a', self.args.model, suite.CASES['p2k'])

    @patch('bench_suite.power_state', return_value=('cool', False))
    @patch('bench_suite.run_chat')
    def test_mismatch_is_recorded_but_not_ranked(self, chat, power):
        chat.side_effect = [(400, text, LOG) for text in (b'w', b'w', b'x', b'y')]
        data, console = io.StringIO(), io.StringIO()
        with redirect_stdout(console), self.assertRaisesRegex(SystemExit, 'Non-comparable'):
            suite.run(self.args, data)
        rows = list(csv.DictReader(io.StringIO(data.getvalue())))
        self.assertEqual([r['comparable'] for r in rows], ['False', 'False'])
        self.assertNotIn('median', console.getvalue())

    @patch('bench_suite.power_state', side_effect=[('cool', False)] * 5 + [('warm', False)])
    @patch('bench_suite.run_chat', return_value=(400, b'hello', LOG))
    def test_rejects_thermal_change(self, chat, power):
        data = io.StringIO()
        with self.assertRaisesRegex(SystemExit, 'power changed'):
            suite.run(self.args, data)
        self.assertEqual(data.getvalue(), '')


if __name__ == '__main__':
    unittest.main()
