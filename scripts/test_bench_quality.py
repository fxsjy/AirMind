"""Model-free checks for paired scoring and the synthetic register."""
import io
import json
import re
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

import bench_quality as q


class QualityTest(unittest.TestCase):
    def test_register(self):
        for length in [2048, 8192, 32768, 65536, 131072]:
            t = q.retrieval(length, 42)
            pairs = re.findall(r'Depot (\d{6}) \| parcel (\d{6})', t.prompt)
            self.assertEqual(len(pairs), len(dict(pairs)))
            indices = [len(pairs) * percent // 100 for percent in (5, 25, 50, 75, 95)]
            self.assertIn(', '.join(pairs[i][0] for i in indices), t.prompt)
            self.assertEqual(t.expected, ','.join(pairs[i][1] for i in indices))
        self.assertEqual(q.retrieval(2048, 42), q.retrieval(2048, 42))
        self.assertNotEqual(q.retrieval(2048, 42).expected, q.retrieval(2048, 7).expected)

    def test_order_and_format(self):
        t = q.retrieval(2048, 42)
        ids = t.expected.split(',')
        self.assertEqual(q.grade(t, ', '.join(ids)), (True, [True] * 5))
        self.assertFalse(q.grade(t, t.expected + ',123456')[0])
        self.assertEqual(q.grade(t, ','.join(reversed(ids)))[1], [False, False, True, False, False])
        tasks = list(q.short_tasks())
        self.assertEqual(len({t.name for t in tasks}), 24)
        for task in tasks:
            self.assertTrue(q.grade(task, task.expected + '\n')[0])
            self.assertFalse(q.grade(task, 'Answer: ' + task.expected)[0])

    def test_format_miss_does_not_hide_a_wrong_final_number(self):
        task = list(q.short_tasks())[1]
        self.assertFalse(q.grade(task, '**8**')[0])
        self.assertTrue(q.answer_value(task, 'Explanation\n\n**8**'))
        self.assertFalse(q.answer_value(task, 'Explanation\n\n**11**'))
        self.assertIsNone(q.answer_value(task, '7^2 = 49'))
        self.assertIsNone(q.answer_value(task, '<think>\n8'))
        self.assertTrue(q.answer_value(list(q.short_tasks())[12], '```\n[8,5,2]\n```'))

    @patch('bench_quality.power_state', side_effect=[('cool', False), ('warm', False)])
    @patch('bench_quality.run_chat')
    def test_measure_records_limit_and_warm_finish(self, chat, power):
        log = ('Ready: ctx=8192, prompt_tokens=2048\n'
               'Prefill: 2048 tok in 2.5s wall (819.2 tok/s) / 2.1s GPU (975.2 tok/s) | '
               'Decode: 96 tok in 1.50s wall (64.00 tok/s)\n'
               '536870912 maximum resident set size')
        task = q.retrieval(2048, 42)
        chat.return_value = (2800, task.expected.encode(), log)
        row = q.measure('candidate', 'test', task, False)
        self.assertIn('--no-spec', chat.call_args.args[0])
        self.assertEqual(row['states'], ['cool', 'warm'])
        self.assertTrue(row['passed'] and row['at_limit'])
        self.assertEqual(row['rss_mib'], 512)

    @patch('bench_quality.power_state', return_value=('cool', True))
    @patch('bench_quality.run_chat')
    def test_low_power_stops_before_launch(self, chat, power):
        with self.assertRaisesRegex(SystemExit, 'Low Power Mode'):
            q.measure('candidate', 'test', q.retrieval(2048, 7), True)
        chat.assert_not_called()

    @patch('bench_quality.measure')
    def test_wrong_value_fails_even_when_both_miss_the_format(self, measure):
        task = list(q.short_tasks())[1]
        def sample(binary, model, t, spec):
            answer = '**8**' if binary == 'old' else '**11**'
            passed, hits = q.grade(t, answer)
            return dict(passed=passed, hits=hits, value_match=q.answer_value(t, answer),
                        states=['cool'], low_power=False, prompt_tokens=50, at_limit=False)
        measure.side_effect = sample
        args = SimpleNamespace(short=True, recall=[], mode='spec', model='test', binaries=['old', 'new'])
        with patch('bench_quality.short_tasks', return_value=[task]), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(SystemExit, 'math-1'):
                q.run(args, io.StringIO())

    @patch('bench_quality.measure')
    def test_lost_position_fails_even_if_total_is_equal(self, measure):
        def sample(binary, model, task, spec):
            return dict(case=task.name, spec=spec, sha256='abc', value_match=None,
                        hits=[binary == 'a', binary == 'b', True, True, True],
                        passed=False, states=['cool'], low_power=False, prompt_tokens=task.length, at_limit=False)
        measure.side_effect = sample
        args = SimpleNamespace(short=False, recall=[2], seeds=[42, 7], mode='both',
                               model='test', binaries=['a', 'b'])
        output = io.StringIO()
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(SystemExit, 'Baseline passes lost'):
            q.run(args, output)
        rows = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual([r['build'] for r in rows], [0, 1, 1, 0] * 2)
        self.assertEqual([r['spec'] for r in rows], [False] * 4 + [True] * 4)


if __name__ == '__main__':
    unittest.main()
