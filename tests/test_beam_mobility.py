"""Подвижность свободной клетки в поисках по очереди (beam(..., mob), ROUNDS_MOB): одинаковые ходы numba и NumPy,
только процессорные лучи и только неразобранные поля, где план не берёт видеокарту."""
import random
import unittest
from unittest import mock

import numpy as np

import checker as ch
import defines as ud
import solver as sv


def solvable_field(rows, cols, seed):
    """Случайное решаемое поле rows x cols (семя seed). Выход - массив numpy"""
    rng = random.Random(seed)
    while True:
        cells = list(range(1, rows * cols)) + [ud.EMPTY_CELL_VALUE]
        rng.shuffle(cells)
        field = np.array(cells).reshape(rows, cols)
        if ch.is_solvable(field):
            return field


def beam_moves(field, costs, fast, mob, spread=0, **options):
    """Ходы одного лучевого поиска с подвижностью mob (fast - numba, иначе NumPy). Выход - список ходов"""
    with mock.patch.multiple(sv, FAST_BEAM=fast, GPU_BEAM=False, deadline=None):
        board = sv.Board(field, costs)
        sv.beam(board, states=64 * field.size, max_width=64, far=0.1, pull=1.0, even=True, spread=spread, mob=mob,
                **options)
    return [tuple(map(int, m)) for m in board.moves]


class TestBeamMobility(unittest.TestCase):
    """Проверяет ходы луча с подвижностью и то, кому план её передаёт."""

    def test_numba_matches_numpy(self):
        """С подвижностью ходы numba и NumPy одинаковы (ранг зависит от пути, отбор одинаковых расположений -
        по рангу в обоих), и подвижность меняет ходы."""
        if sv.fastbeam is None:
            self.skipTest('нет numba')
        changed = 0
        for seed, (rows, cols) in enumerate(((5, 5), (6, 6), (5, 7), (7, 7))):
            field = solvable_field(rows, cols, seed)
            for costs in (np.ones(4, np.int64), np.array([3, 1, 2, 1])):
                for spread in (0, 8):
                    with self.subTest(seed=seed, costs=costs.tolist(), spread=spread):
                        moves = beam_moves(field, costs, True, sv.ROUNDS_MOB, spread)
                        self.assertEqual(moves, beam_moves(field, costs, False, sv.ROUNDS_MOB, spread))
                        changed += moves != beam_moves(field, costs, True, 0.0, spread)
        self.assertGreater(changed, 0)

    def test_mobility_beam_stays_on_cpu(self):
        """Луч с подвижностью не идёт на видеокарту, даже если её просят: ядра её не считают."""
        field = solvable_field(5, 5, 3)
        costs = np.ones(4, np.int64)
        backend = mock.Mock(MAXLINE=1000)
        with mock.patch.object(sv, 'gpu_ready', return_value=True), \
                mock.patch.object(sv, 'gpu_backend', return_value=backend), \
                mock.patch.object(sv, 'GPU_BEAM_MIN_WIDTH', 1), \
                mock.patch.object(sv, '_gpu_levels', side_effect=AssertionError('видеокарта')) as levels:
            with self.assertRaises(AssertionError):
                beam_moves(field, costs, sv.fastbeam is not None, 0.0, gpu=True)
            levels.reset_mock()
            moves = beam_moves(field, costs, sv.fastbeam is not None, sv.ROUNDS_MOB, gpu=True)
            levels.assert_not_called()
        self.assertEqual(moves, beam_moves(field, costs, sv.fastbeam is not None, sv.ROUNDS_MOB))

    def test_solve_rounds_gpu_search_without_mobility(self):
        """В поисках по очереди первый поиск на видеокарте - без подвижности, лучи на процессоре - с ней."""
        field = solvable_field(6, 6, 1)
        calls = []

        def record(board, **options):
            """Запоминает параметры луча, ходов не делает"""
            calls.append((options.get('gpu'), options.get('mob')))
            return 0

        with mock.patch.object(sv, 'beam', side_effect=record), mock.patch.object(sv, 'deadline', None):
            sv.solve_rounds(field, np.ones(4, np.int64), field.size, 1, first=2, gpu=True, mob=sv.ROUNDS_MOB)
        self.assertEqual(calls[0], (True, 0.0))
        self.assertTrue(calls[1:])
        self.assertTrue(all(call == (False, sv.ROUNDS_MOB) for call in calls[1:]))

    def test_big_variant_gpu_task_without_mobility(self):
        """Вариант поисков по очереди передаёт подвижность solve_rounds, кроме варианта с поиском на видеокарте."""
        field = solvable_field(6, 6, 2)
        costs = np.ones(4, np.int64)
        empty = [None] * (1 + len(sv.ROUNDS_WINDOWS))
        with mock.patch.object(sv, 'solve_rounds', return_value=empty) as rounds, \
                mock.patch.object(sv, '_gpu_until', return_value=None):
            sv._big_variant('rounds', field, costs, (1, field.size, 0, False, 0), mob=sv.ROUNDS_MOB)
            self.assertEqual(rounds.call_args.kwargs.get('mob'), sv.ROUNDS_MOB)
            sv._big_variant('rounds', field, costs, (1, field.size, 0, False, 0, 2, True), mob=sv.ROUNDS_MOB)
            self.assertNotIn('mob', rounds.call_args.kwargs)
            self.assertTrue(rounds.call_args.kwargs['gpu'])
            sv._big_variant('rounds', field, costs, (1, field.size, 0, False, 0))
            self.assertNotIn('mob', rounds.call_args.kwargs)

    def test_plan_gives_mobility_only_to_rounds(self):
        """План передаёт подвижность только задачам поисков по очереди; без неё аргументы задач прежние."""
        field = solvable_field(4, 4, 0)
        costs = np.ones(4, np.int64)
        param = (1, field.size, 0, False, 0)
        plan = [('Поиски', 'rounds', param), ('Жадная установка', 'greedy', 1)]
        for mob in (0.0, sv.ROUNDS_MOB):
            with self.subTest(mob=mob), mock.patch.object(sv, '_run') as run:
                sv._run_candidate_plan(field, costs, plan, None, mob=mob)
                tasks = run.call_args.args[2]
                self.assertEqual([args for _, _, args in tasks], [('rounds', param), ('greedy', 1)])
                (_, rounds_task, _), (_, greedy_task, _) = tasks
                self.assertIs(greedy_task, sv._best_candidates)
                if mob:
                    self.assertIs(rounds_task.func, sv._best_candidates)
                    self.assertEqual(rounds_task.keywords, {'mob': mob})
                else:
                    self.assertIs(rounds_task, sv._best_candidates)

    def test_mobility_only_without_gpu_in_plan(self):
        """Подвижность получают поля, где план не берёт видеокарту: без неё - да, а 30 x 30 с -f и видеокартой
        (первый поиск на ней) - нет."""
        field = solvable_field(30, 30, 5)
        costs = np.ones(4, np.int64)
        modes = sv._plan_modes(field, True, True, True, True)
        for ready in (False, True):
            with self.subTest(gpu=ready), mock.patch.multiple(sv, _force=True, all_methods=False), \
                    mock.patch.object(sv, 'gpu_ready', return_value=ready), \
                    mock.patch.object(sv, '_run_candidate_plan', return_value=[]) as run:
                sv._solve_candidates(field, costs, *modes[:1], True, object(), *modes[1:], long_budget=True)
                plan = run.call_args.args[2]
                self.assertTrue(any(kind == 'rounds' for _, kind, _ in plan))
                gpu = any(kind == 'reach_gpu' or kind == 'rounds' and param[-1] is True for _, kind, param in plan)
                self.assertEqual(gpu, ready)
                self.assertEqual(run.call_args.kwargs.get('mob'), None if ready else sv.ROUNDS_MOB)

    def test_no_mobility_on_mostly_placed_field(self):
        """Поле 30 x 30, где на местах больше половины фишек (перемешаны первые 200 клеток), подвижности
        не получает и без видеокарты: с ней на почти собранном patch32 было хуже."""
        rng = random.Random(7)
        cells = list(range(1, 900)) + [ud.EMPTY_CELL_VALUE]
        head = cells[:200]
        rng.shuffle(head)
        field = np.array(head + cells[200:]).reshape(30, 30)
        if not ch.is_solvable(field):
            field.flat[[0, 1]] = field.flat[[1, 0]]
        self.assertTrue(ch.is_solvable(field))
        self.assertGreater(2 * ch.count_placed(field), field.size - 1)
        modes = sv._plan_modes(field, True, True, True, True)
        with mock.patch.multiple(sv, _force=True, all_methods=False), \
                mock.patch.object(sv, 'gpu_ready', return_value=False), \
                mock.patch.object(sv, '_run_candidate_plan', return_value=[]) as run:
            sv._solve_candidates(field, np.ones(4, np.int64), *modes[:1], True, object(), *modes[1:], long_budget=True)
        self.assertTrue(any(kind == 'rounds' for _, kind, _ in run.call_args.args[2]))
        self.assertIsNone(run.call_args.kwargs.get('mob'))


if __name__ == '__main__':
    unittest.main()
