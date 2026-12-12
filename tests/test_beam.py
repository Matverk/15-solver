"""Регрессии сохранения ветвей луча, оценок на исходных ценах, оценки отсечённой ветви и её ограниченного повторного поиска."""
import unittest
from unittest import mock

import numpy as np

import beamprefix as bp
import checker as ch
import solver as sv


class TestBeamPrefix(unittest.TestCase):
    """Проверяет воспроизведение дополнительного пути и сохранение исходного ответа луча."""

    def test_incremental_values(self):
        """Оценки родителей совпадают с независимым повторением ходов при нулевых и разных ценах."""
        field = np.array([[6, 10, 5, 8], [1, 3, 7, 4], [-1, 2, 9, 11]])
        for costs in (np.array([3, 7, 11, 2]), np.array([0, 7, 0, 3]), np.zeros(4, dtype=int),
                      np.array([2**61, 1, 2**62, 17])):
            for mode in (bp.BY_SCORE, bp.BY_BOUND):
                with self.subTest(costs=costs.tolist(), mode=mode):
                    tracker = bp.BeamPrefix(field, costs, False, mode)
                    board = sv.Board(field, costs)
                    self.assertTrue(tracker.start(board, None, 64))
                    parents, common = [], bytearray()
                    rng = np.random.default_rng(31)
                    initial = ch.check_order(field, costs, []).target
                    initial_bound = sv.full_solve_bounds(field, costs)[0]
                    offsets = (-board.cols, board.cols, -1, 1)
                    previous = -1
                    for depth in range(1, 101):
                        blank = board.blank
                        # Луч исключает немедленный возврат, а Board вычёркивает такую пару из записанного ORDER.
                        neighbours = [cell for cell, _ in board.nbrs[blank] if cell != previous]
                        source = int(rng.choice(neighbours))
                        direction = offsets.index(source - blank)
                        previous = blank
                        encoded = bp.mark_edge(np.array([direction], dtype=np.uint32),
                                               board.cells[source] - 1, source, blank, board.cols, mode)
                        links = tracker.retain(encoded, np.uint16, depth)
                        parents.append(links)
                        board.step_blank(source)
                        result = ch.check_order(field, costs, board.moves)
                        expected = (initial_bound - result.cost - sv.full_solve_bounds(result.final_field, costs)[0]
                                    if mode == bp.BY_BOUND else result.target - initial)
                        self.assertEqual(int(tracker.values[0]), expected)
                        sv._commit_parents(parents, common, (0, 0, depth, 0), 1, tracker)
                    self.assertEqual(bp.moves_from(field, bp.directions(parents, common, 100, 0)), board.moves)
                    if tracker.path:
                        result = ch.check_order(field, costs, bp.moves_from(field, tracker.path))
                        self.assertEqual(result.target - initial, tracker.record_value)

    def test_pruned_history_keeps_live_paths(self):
        """Чистка истории оставляет прежними пути всех расположений последнего уровня и лучшего, а записей меньше."""
        rng = np.random.default_rng(1130)
        pruned = committed = 0
        for kind in (np.uint16, np.uint32):
            for spread in (2, 12):      # пути сходятся к общему предку быстро и медленно
                reference, parents, common = [], [], bytearray()
                best, size = (0, 0, 0, 0), 1
                for depth in range(1, 151):
                    previous, size = size, int(rng.integers(40, 80))
                    owners = np.sort(rng.integers(0, spread, size) * previous // spread + rng.integers(0, 2, size))
                    owners = np.minimum(owners, previous - 1)
                    links = (owners * 4 + rng.integers(0, 4, size)).astype(kind)
                    reference.append(links)
                    parents.append(links.copy())
                    if rng.random() < 0.1:
                        best = 0, 0, depth, int(rng.integers(size))
                    if rng.random() < 0.2:
                        known = sv._commit_parents(parents, common, best, size)
                        self.assertEqual(known, len(common))
                        nodes = [(depth, index) for index in range(size)] + [best[2:]] * bool(best[2])
                        for node in nodes:
                            self.assertEqual(bp.directions(parents, common, *node),
                                             bp.directions(reference, bytearray(), *node))
                        held = parents[len(common):]
                        self.assertTrue(all(level is None for level in parents[:len(common)]))
                        self.assertLessEqual(sum(map(len, held)), sum(map(len, reference[len(common):])))
                        pruned += sum(isinstance(level, sv._Ancestors) for level in held)
                        committed = max(committed, len(common))
        self.assertGreater(pruned, 100)
        self.assertGreater(committed, 50)

    def test_history_pause_depends_on_what_is_left(self):
        """Чистка повторяется не чаще заданного и не раньше, чем новых записей станет намного больше оставшихся."""
        levels = [None, None, np.zeros(30), np.zeros(70)]
        with mock.patch.object(sv, 'BEAM_COMMIT_PAYBACK', 32):
            self.assertEqual(sv._commit_pause(levels, bytearray(2), 10, 5), 320)
            self.assertEqual(sv._commit_pause(levels, bytearray(2), 10, 500), 500)
            self.assertEqual(sv._commit_pause(levels[:2], bytearray(2), 10, 5), 5)

    def test_original_board_only(self):
        """Проба ширины и поиск с изменённой доски сохраняют возможность захватить исходный луч."""
        field = np.array([[1, 2, 3], [4, -1, 5]])
        costs = np.ones(4, dtype=int)
        tracker = bp.BeamPrefix(field, costs, True, bp.BY_SCORE)
        board = sv.Board(field, costs)
        self.assertFalse(tracker.start(board, 20, 64))
        moved = sv.Board(field, costs)
        moved.step_blank(5)
        self.assertFalse(tracker.start(moved, None, 64))
        self.assertTrue(tracker.start(board, None, 64))
        self.assertFalse(tracker.start(board, None, 64))

    def test_context_reset_after_error(self):
        """Ошибка работника восстанавливает контекст и не переносит историю в следующую задачу."""
        field = np.array([[1, 2, 3], [4, -1, 5]])
        token = bp.current.set(None)
        try:
            with mock.patch.object(sv, '_rank_candidates', side_effect=RuntimeError('проверка')):
                with self.assertRaisesRegex(RuntimeError, 'проверка'):
                    sv._best_candidates(field, np.ones(4, dtype=int), 'far', (0.2, 0.8))
            self.assertIsNone(bp.current.get())
        finally:
            bp.current.reset(token)

    def test_same_paths_after_history_release(self):
        """NumPy и Numba дают одинаковые основной и дополнительный пути при освобождении родителей."""
        field = np.array([[6, 10, 5, 8], [1, 3, 7, 4], [-1, 2, 9, 11]])
        costs = np.array([3, 7, 11, 2])
        for force, mode in ((False, bp.BY_SCORE), (True, bp.BY_SCORE), (True, bp.BY_BOUND)):
            answers = []
            for fast in (False, True):
                if fast and sv.fastbeam is None:
                    continue
                for every in (1, 10**9):
                    tracker = bp.BeamPrefix(field, costs, force, mode)
                    token = bp.current.set(tracker)
                    try:
                        with mock.patch.multiple(sv, FAST_BEAM=fast, GPU_BEAM=False, deadline=None,
                                                 BEAM_COMMIT_LEVELS=every, BEAM_COMMIT_STATES=10**12):
                            board = sv.Board(field, costs)
                            sv.beam(board, states=2000, max_width=64, far=0.2, pull=0.8, even=True)
                    finally:
                        bp.current.reset(token)
                    self.assertTrue(tracker.started)
                    self.assertIsNotNone(tracker.path)
                    extra = bp.moves_from(field, tracker.path)
                    ch.check_order(field, costs, extra)
                    answers.append((board.moves, extra, getattr(tracker, 'goal_path', None)))
            self.assertTrue(all(answer == answers[0] for answer in answers))

    def test_expensive_goal_before_pruning(self):
        """Дорогой последний ход восстанавливается из корня и из удержанного родителя даже при отрицательной F."""
        costs = np.array([1, 1, 2000, 0])
        cases = (([[1, 2, 3], [4, -1, 5]], [3], 2000), ([[1, -1, 3], [4, 2, 5]], [1, 3], 2001))
        for cells, expected, price in cases:
            field = np.array(cells)
            for fast in (False, True):
                if fast and sv.fastbeam is None:
                    continue
                with self.subTest(cells=cells, fast=fast):
                    tracker = bp.BeamPrefix(field, costs, True, bp.BY_SCORE)
                    token = bp.current.set(tracker)
                    try:
                        with mock.patch.multiple(sv, FAST_BEAM=fast, deadline=None, BEAM_COMMIT_LEVELS=1):
                            board = sv.Board(field, costs)
                            sv.beam(board, states=2000, max_width=1, even=True, stall=0)
                    finally:
                        bp.current.reset(token)
                    self.assertLess(ch.check_order(field, costs, board.moves).placed, field.size - 1)
                    self.assertEqual(tracker.goal_path, bytearray(expected))
                    answer = ch.check_order(field, costs, bp.moves_from(field, tracker.goal_path))
                    self.assertEqual((answer.placed, answer.cost), (field.size - 1, price))
                    self.assertLess(answer.target, 0)

    def test_goal_available_at_deadline(self):
        """Если достройка уже не успеет начаться, совпадающий с ней проверенный полный путь всё равно участвует."""
        field = np.array([[1, 2, 3], [4, -1, 5]])
        costs = np.array([1, 1, 2000, 0])

        def found(*args):
            """Сохраняет одну и ту же ветвь как полную и как выбранную для достройки."""
            tracker = bp.current.get()
            tracker.path = bytearray([3])
            tracker.offer_goal(tracker.path)
            return None, None, []

        with mock.patch.multiple(sv, _force=True), mock.patch.object(sv, '_late', return_value=True), \
                mock.patch.object(sv, '_rank_candidates', side_effect=found), mock.patch.object(sv, '_complete') as finish:
            order, index, values = sv._best_candidates(field, costs, 'far', None)
        finish.assert_not_called()
        self.assertEqual(index, bp.GOAL_INDEX)
        self.assertEqual(values, [(bp.GOAL_INDEX, -1500)])
        self.assertEqual(ch.check_order(field, costs, order).target, -1500)

class TestBeamReturn(unittest.TestCase):
    """Проверяет решение о возврате на двух законных путях с разной нагрузкой по осям."""

    def test_original_prices_and_tie(self):
        """Одинаковые по длине достройки сравниваются в исходных ценах, при равенстве сохраняется основной путь."""
        field = np.array([[1, 2, 3], [4, 5, 6], [7, -1, 8]])
        work = np.ones(4, dtype=int)
        board = sv.Board(field, work)
        # Пять обходов прямоугольника возвращают на места пять фишек на его периметре.
        horizontal = (3,) + (0, 2, 2, 1, 3, 3) * 5
        vertical = (3,) + (0, 0, 2, 1, 1, 3) * 5
        regular = bp.moves_from(field, horizontal)
        backup = bp.moves_from(field, vertical)
        depth = 7

        def replay(trial, *, levels, divert):
            """Выдаёт заданный путь и проверяет глубину возврата и размер отсечённой группы."""
            self.assertEqual(divert, (depth, sv.RETURN_GROUP))
            self.assertEqual(levels, depth + sv.BEAM_STALL)
            trial.apply_moves(backup)
            return levels

        for prices, sign in (((1, 1, 9, 9), 1), ((9, 9, 1, 1), -1), ((1, 1, 1, 1), 0)):
            with self.subTest(prices=prices):
                original = np.array(prices)
                first, second = (ch.check_order(field, original, p) for p in (regular, backup))
                self.assertEqual((first.placed, second.placed), (8, 8))
                self.assertEqual(np.sign(second.target - first.target), sign)
                return_search = sv._BeamReturn(work, original)
                with mock.patch.multiple(sv, _force=True, deadline=None, interrupted=False), \
                        mock.patch.object(sv, 'beam', side_effect=replay), \
                        mock.patch.object(sv, '_complete', wraps=sv._complete) as complete:
                    found = return_search.alternative(board, horizontal, depth, {})
                self.assertTrue(return_search.attempted)
                self.assertEqual(found, backup if sign > 0 else None)
                self.assertEqual(complete.call_count, 2)
                self.assertTrue(all(call.args[1] is work for call in complete.call_args_list))
                self.assertEqual(board.moves, [])

    def test_replay_ends_before_return(self):
        """Короткий повтор расходует одну попытку и останавливается до сравнения достроек."""
        field = np.array([[1, 2, 3], [4, -1, 5]])
        costs = np.ones(4, dtype=int)
        board = sv.Board(field, costs)
        return_search = sv._BeamReturn(costs, costs)
        with mock.patch.object(sv, 'beam', return_value=2), mock.patch.object(sv, '_complete') as complete:
            found = return_search.alternative(board, (3,), 3, {})
        self.assertIsNone(found)
        self.assertTrue(return_search.attempted)
        complete.assert_not_called()

if __name__ == '__main__':
    unittest.main()
