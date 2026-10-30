"""Контракт полного решения, времени и CLI. python -m unittest tests.test_force"""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np
import checker as ch
import defines as ud
import main
import solver as sv

E = ud.EMPTY_CELL_VALUE


def worker_force_probe(field, costs):
    """Задача должна видеть force после spawn initializer."""
    board = sv.Board(field, costs)
    board.solve_final_block(0, 0)
    return sv._force, board.moves


def worker_checkpoint_probe(field, costs, moves):
    """Истечение времени после полного кандидата, внутри worker polishing."""
    def expire(*args, **kwargs):
        sv.deadline = time.monotonic() - 1
        sv._check_force_time()
    sv.deep_polish = expire
    return sv._candidates(field, costs, 'finish', moves)


class ForceSolve(unittest.TestCase):
    def setUp(self):
        self.saved = {name: getattr(sv, name) for name in
                      ('deadline', 'reserve', 'interrupted', 'workers', 'GPU_BEAM', 'FAST_POLISH',
                       'answer_method', '_force', '_force_state')}
        sv.deadline, sv.reserve, sv.interrupted = None, 0.0, False
        sv.workers, sv.GPU_BEAM, sv.FAST_POLISH = 1, False, False
        self.field = np.array([[1, 2], [E, 3]])
        self.costs = np.array([1000] * 4)

    def tearDown(self):
        for name, value in self.saved.items():
            setattr(sv, name, value)

    def result(self, field=None, costs=None):
        field = self.field if field is None else field
        costs = self.costs if costs is None else costs
        moves = sv.solve(field, costs, force=True)
        result = ch.check_order(field, costs, moves)
        self.assertEqual(result.placed, field.size - 1)
        return moves, result

    def test_expensive_completion_and_normal_mode_unchanged(self):
        self.assertEqual(sv.solve(self.field, self.costs), [])
        moves, result = self.result()
        self.assertEqual(result.cost, 1000)
        self.assertEqual(result.target, -700)
        self.assertEqual(moves, [[3, ud.LEFT_IVAL]])
        self.assertEqual(sv.solve(self.field, self.costs), [])
        self.assertFalse(sv._force)

    def test_asymmetric_and_zero_costs(self):
        for costs in ([4, 7, 250, 0], [0, 0, 0, 0]):
            _, result = self.result(costs=np.array(costs))
            self.assertEqual(result.cost, costs[2])

    def test_linear_fields(self):
        for field in (np.array([[1, E, 2, 3]]), np.array([[1], [E], [2], [3]])):
            _, result = self.result(field)
            self.assertEqual(result.cost, 2000)

    def test_unsolvable_rejected_before_search(self):
        for field in (np.array([[2, 1], [3, E]]), np.array([[2, 1, E]])):
            with mock.patch.object(sv, '_solve') as search:
                with self.assertRaisesRegex(ValueError, 'нельзя собрать'):
                    sv.solve(field, self.costs, force=True)
                search.assert_not_called()

    def test_expired_deadline_and_already_solved(self):
        sv.deadline = time.monotonic() - 1
        with self.assertRaises(sv.ForceTimeoutError):
            sv.solve(self.field, self.costs, force=True)
        self.assertFalse(sv._force)
        self.assertEqual(sv.solve(np.array([[1, 2], [3, E]]), self.costs, force=True), [])

    def test_deadline_keeps_best_full_and_ignores_partial(self):
        direct = [[3, ud.LEFT_IVAL]]
        expensive = direct + [[3, ud.RIGHT_IVAL], [3, ud.LEFT_IVAL]]

        def search(field, costs, rounds):
            sv._remember_full(field, costs, expensive)
            sv._remember_full(field, costs, [])  # higher F but incomplete
            sv._remember_full(field, costs, direct)
            sv.deadline = time.monotonic() - 1
            sv._check_force_time()

        with mock.patch.object(sv, '_solve', side_effect=search):
            moves, result = self.result()
        self.assertEqual(moves, direct)
        self.assertEqual(result.cost, 1000)
        self.assertTrue(sv.interrupted)

    def test_nested_force_timeout_keeps_outer_full_answer(self):
        direct = [[3, ud.LEFT_IVAL]]

        def search(field, costs, rounds):
            if field.shape == (2, 2):
                sv._remember_full(field, costs, direct)
                sv.deadline = time.monotonic() - 1
                return sv.solve(np.array([[1, E, 2]]), costs, force=True)
            self.fail('Expired nested solve should stop before search')

        with mock.patch.object(sv, '_solve', side_effect=search):
            self.assertEqual(self.result()[0], direct)
        self.assertTrue(sv.interrupted)

    def test_prefix_can_only_finish_at_a_full_state(self):
        direct = [[3, ud.LEFT_IVAL]]

        def search(field, costs, rounds):
            return sv.best_prefix(field, costs, direct + [[3, ud.RIGHT_IVAL]])

        with mock.patch.object(sv, '_solve', side_effect=search):
            self.assertEqual(self.result()[0], direct)

    def test_every_method_completes_its_partial_candidate(self):
        cases = [('begin', ('beam', {}), '_begin', []),
                 ('far', None, '_far_beams', [[]]),
                 ('greedy', 0, '_greedy_order', []),
                 ('reach', 8, '_reach_beam', [[]]),
                 ('reach_gpu', 8, '_reach_beam', [[]]),
                 ('rounds', (), '_big_variant', [[]]),
                 ('middle', 6, '_big_variant', [[]])]
        for kind, param, function, returned in cases:
            with self.subTest(kind=kind):
                def search(field, costs, rounds):
                    return sv._candidates(field, costs, kind, param)[0]
                with mock.patch.object(sv, '_solve', side_effect=search), \
                     mock.patch.object(sv, function, return_value=returned), \
                     mock.patch.object(sv, 'deep_polish', side_effect=lambda f, c, m: m):
                    self.result()

    def test_general_construction_ignores_economic_stop(self):
        # A real constructive path beyond the exact 9-cell solver, with a negative F.
        field = np.arange(1, 13).reshape(3, 4)
        field[-1, -1], field[-1, -2] = 11, E
        with mock.patch.object(sv, 'exact_search_fits', return_value=False), \
             mock.patch.object(sv, '_solve_candidates', return_value=[]), \
             mock.patch.object(sv, 'deep_polish', side_effect=lambda f, c, m, *a: m), \
             mock.patch.object(sv, '_final_polish', side_effect=lambda f, c, m: m):
            _, result = self.result(field, np.array([2000] * 4))
        self.assertLess(result.target, 0)
        self.assertEqual(result.cost, 2000)

    def test_rounds_window_checkpoint_survives_later_deadline(self):
        field = np.arange(1, 13).reshape(3, 4)
        field[-1, -1], field[-1, -2] = 11, E
        original_restore = sv.Board._restore

        def window(region, *args, **kwargs):
            region.step_blank(11)
            return True

        def restore_then_expire(board, snap):
            original_restore(board, snap)
            sv.deadline = time.monotonic() - 1
            sv._check_force_time()

        def variant(kind, field, costs, param):
            return sv.solve_rounds(field, costs, start_cells=12, windows=((2, 0),))

        sv._force = True
        with mock.patch.object(sv, '_big_variant', side_effect=variant), \
             mock.patch.object(sv, 'beam'), \
             mock.patch.object(sv, '_edge_window', side_effect=window), \
             mock.patch.object(sv.Board, '_restore', restore_then_expire):
            found = sv._candidates(field, self.costs, 'rounds', ())
        self.assertEqual(ch.check_order(field, self.costs, found[0]).placed, 11)
        self.assertIsNone(sv._force_state)

    def test_spawn_keeps_full_candidate_when_polishing_times_out(self):
        sv._force = True
        pool = sv._pool(1)
        try:
            found, cut = pool.submit(sv._task, None, 0, 0, worker_checkpoint_probe,
                                      self.field, self.costs, [[3, ud.LEFT_IVAL]]).result(timeout=30)
        finally:
            pool.shutdown()
        self.assertTrue(cut)
        self.assertEqual(ch.check_order(self.field, self.costs, found[0]).placed, 3)

    def test_spawn_worker_gets_force(self):
        sv._force = True
        pool = sv._pool(1)
        try:
            forced, moves = pool.submit(worker_force_probe, self.field, self.costs).result(timeout=30)
        finally:
            pool.shutdown()
        self.assertTrue(forced)
        self.assertEqual(ch.check_order(self.field, self.costs, moves).placed, 3)


class ForceCLI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.input = Path(self.tmp.name) / 'input.txt'
        self.output = Path(self.tmp.name) / 'output.txt'
        self.field = np.array([[1, 2], [E, 3]])
        self.costs = np.array([1000] * 4)
        main.writeout_result(self.input, 200, self.field, self.costs, [])

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, *args):
        return subprocess.run([sys.executable, str(Path(main.__file__)), str(self.input), str(self.output),
                               '--cpu', '-mp', '1', *args], capture_output=True, text=True, timeout=30)

    def test_cli_aliases_and_gpu_selectors(self):
        for flag in ('-f', '--force'):
            result = self.run_main(flag, '-t', '0', '--gpu-rounds', 'full', '--gpu-budget=adaptive')
            self.assertEqual(result.returncode, 0, result.stderr)
            field, costs, moves = main.process_input_data(self.output)
            self.assertEqual(ch.check_order(field, costs, moves).placed, 3)

    def test_timeout_preserves_existing_output(self):
        self.output.write_text('previous result')
        result = self.run_main('--force', '-t', '0.000000001')
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(self.output.read_text(), 'previous result')

    def test_unsolvable_exit_one(self):
        main.writeout_result(self.input, 0, np.array([[2, 1], [3, E]]), self.costs, [])
        result = self.run_main('-f')
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertFalse(self.output.exists())

    def test_supplied_order_must_be_complete(self):
        main.writeout_result(self.input, 0, self.field, self.costs, [[1, ud.DOWN_IVAL]])
        self.assertEqual(self.run_main('-f').returncode, 1)
        main.writeout_result(self.input, 0, self.field, self.costs, [[3, ud.LEFT_IVAL]])
        self.assertEqual(self.run_main('-f').returncode, 0)
        self.assertFalse(self.output.exists())  # supplied ORDER is checked, not regenerated

    def test_invalid_gpu_option_and_help(self):
        self.assertEqual(self.run_main('--gpu-rounds', 'invalid').returncode, 1)
        self.assertEqual(self.run_main('--gpu-budget', 'invalid').returncode, 1)
        result = self.run_main('--help')
        self.assertEqual(result.returncode, 0)
        self.assertIn('--force', result.stdout)

    def test_atomic_writer_preserves_old_file_on_failure(self):
        self.output.write_text('previous result')
        with mock.patch.object(main.os, 'replace', side_effect=OSError('disk error')):
            with self.assertRaises(OSError):
                main.writeout_result(self.output, 0, self.field, self.costs, [])
        self.assertEqual(self.output.read_text(), 'previous result')
        self.assertEqual(sorted(p.name for p in Path(self.tmp.name).iterdir()), ['input.txt', 'output.txt'])


if __name__ == '__main__':
    unittest.main()
