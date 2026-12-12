"""Проверки достоверности измерений: ошибочный ответ не становится результатом."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

import main
from tools import measure


class MeasureValidation(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.source, self.answer = self.folder / 'input.txt', self.folder / 'answer.txt'
        self.field, self.costs = np.array([[1, 2], [-1, 3]]), np.array([1000] * 4)
        main.writeout_result(self.source, 200, self.field, self.costs, [])

    def test_full_and_partial_with_actual_cost(self):
        main.writeout_result(self.answer, 200, self.field, self.costs, [])
        self.assertFalse(measure.validate_answer(self.source, self.answer, False)['full'])
        with self.assertRaises(ValueError):
            measure.validate_answer(self.source, self.answer, True)
        main.writeout_result(self.answer, -700, self.field, self.costs, [[3, 1]])
        result = measure.validate_answer(self.source, self.answer, True)
        self.assertEqual((result['F'], result['cost'], result['moves']), (-700, 1000, 1))

    def test_bad_header_move_and_incomplete_file(self):
        for score, moves in ((-699, [[3, 1]]), (-700, [[3, 2]])):
            with self.subTest(score=score, moves=moves):
                main.writeout_result(self.answer, score, self.field, self.costs, moves)
                with self.assertRaises(ValueError):
                    measure.validate_answer(self.source, self.answer, True)
        main.writeout_result(self.answer, -700, self.field, self.costs, [[3, 1]])
        self.answer.write_text(self.answer.read_text(encoding='utf-8')[:-1], encoding='utf-8')
        with self.assertRaises(ValueError):
            measure.validate_answer(self.source, self.answer, True)

    def test_foreign_field_and_costs_rejected(self):
        for field, costs in ((np.array([[1, 2], [3, -1]]), self.costs), (self.field, np.array([1] * 4))):
            main.writeout_result(self.answer, 200, field, costs, [])
            with self.assertRaises(ValueError):
                measure.validate_answer(self.source, self.answer, False)

    def test_gpu_requires_hardware_and_rejects_simulator(self):
        with mock.patch.dict('os.environ', {'NUMBA_ENABLE_CUDASIM': '0'}):
            with self.assertRaises(ValueError):
                measure.require_gpu({'gpu_inventory': {'returncode': None, 'stdout': ''}}, 'RTX 5070 Ti')
            measure.require_gpu({'gpu_inventory': {'returncode': 0, 'stdout': 'NVIDIA GeForce RTX 5070 Ti'}},
                                'RTX 5070 Ti')
        with mock.patch.dict('os.environ', {'NUMBA_ENABLE_CUDASIM': '1'}):
            with self.assertRaises(ValueError):
                measure.require_gpu({}, 'RTX 5070 Ti')

    def test_real_cli_series_and_profile(self):
        run = subprocess.run([sys.executable, str(measure.ROOT / 'tools/measure.py'), str(self.source),
                              '--output', str(self.folder / 'results'), '--backends', 'cpu', '--modes', 'force',
                              '--seconds', '0.2', '--repeats', '1', '--warmups', '0', '--profile'],
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        series = next((self.folder / 'results').iterdir())
        rows = [json.loads(path.read_text()) for path in sorted((series / 'runs').glob('*/result.json'))]
        self.assertEqual([r['phase'] for r in rows], ['first', 'measured', 'profile'])
        self.assertEqual([r['eligible'] for r in rows], [False, True, False])
        self.assertTrue(all(r['F'] == -700 and r['full'] and not r['actual_gpu_used'] for r in rows))
        events = measure.events_at(series / 'runs/0002/events')
        self.assertTrue(any(e['kind'] == 'stats' and 'solve' in e['functions'] for e in events))

    def test_gpu_request_without_search_is_excluded(self):
        args = measure.parser().parse_args([str(self.source), '--seconds', '0.2', '--grace', '30'])
        row = measure.run_one(measure.ROOT, self.source, self.folder / 'run',
                              {'backend': 'gpu', 'mode': 'force', 'phase': 'measured'}, args,
                              self.folder / 'cache')
        self.assertTrue(row['answer_valid'])
        self.assertFalse(row['actual_gpu_used'])
        self.assertFalse(row['eligible'])
        self.assertEqual(row['status'], 'gpu_not_used')

    def test_spawn_preserves_force_and_instruments_child(self):
        probe = self.folder / 'probe.py'
        events = self.folder / 'events'
        events.mkdir()
        probe.write_text('''import os, sys
sys.path[:0] = [sys.argv[1], os.path.join(sys.argv[1], 'tools')]
import solver as sv
import numpy as np
import measure_run
if __name__ == '__main__':
    os.environ['SOLVER_MEASURE_EVENTS'] = sys.argv[2]
    os.environ['SOLVER_MEASURE_PROFILE'] = '1'
    measure_run.install()
    sv._force = True
    with sv._pool(1) as pool:
        moves, cut = pool.submit(sv._task, None, 0, 1, sv.construct,
                                np.array([[1, 2], [-1, 3]]), np.array([1000] * 4)).result(timeout=30)
    assert moves == [(3, 1)] or moves == [[3, 1]], moves
''', encoding='utf-8')
        run = subprocess.run([sys.executable, str(probe), str(measure.ROOT), str(events)],
                             capture_output=True, text=True, timeout=40)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        records = measure.events_at(events)
        self.assertEqual(len({e['pid'] for e in records if e['kind'] == 'ready'}), 2)
        self.assertTrue(any(e['kind'] == 'stats' and '_task' in e['functions'] for e in records))


if __name__ == '__main__':
    unittest.main()
