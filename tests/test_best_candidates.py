"""Рабочий процесс возвращает один окончательный путь и скалярные оценки всех вариантов."""
import os
import unittest
from unittest import mock
import weakref

import numpy as np

import checker as ch
import defines as ud
import solver as sv


class TrackedMoves(list):
    """Путь со слабой ссылкой для проверки отсутствия скрытого удержания проигравших вариантов."""


def initialize_worker(force):
    """Готовит процесс в режиме force; для проверки передачи данных не нужна компиляция ускорителя."""
    sv._quiet(False, force)
    sv.FAST_POLISH = False


def reduce_fixture(field, costs):
    """Создаёт несколько готовых путей в работнике и возвращает пакет настоящего _best_candidates."""
    tile = field.size - 1
    direct = [[tile, ud.LEFT_IVAL]]
    detour = direct + [[tile, ud.RIGHT_IVAL], [tile, ud.LEFT_IVAL]]
    with mock.patch.object(sv, '_candidates', return_value=[detour, None, direct, []]):
        reduced = sv._best_candidates(field, costs, 'rounds', (1, field.size, 0, False, 0))
    return os.getpid(), sv._force, reduced


class BestCandidates(unittest.TestCase):
    def setUp(self):
        """Изолирует настройки и создаёт легальные прямой и обходной пути к одному полному полю."""
        state = mock.patch.multiple(sv, _force=False, deadline=None, reserve=0.0,
                                    interrupted=False, progress=None, workers=1, GPU_BEAM=False)
        state.start()
        self.addCleanup(state.stop)
        self.field = np.arange(1, 13).reshape(3, 4)
        self.field[-1, -2:] = ud.EMPTY_CELL_VALUE, 11
        self.costs = np.ones(4, dtype=int)
        self.direct = [[11, ud.LEFT_IVAL]]
        self.detour = self.direct + [[11, ud.RIGHT_IVAL], [11, ud.LEFT_IVAL]]

    def test_best_nonzero_variant_preserves_all_scores_and_arguments(self):
        """Выбор не ограничен первым вариантом, а кортеж параметров существующего метода сохраняется."""
        params = (1, self.field.size, 0, False, 0)
        variants = [self.detour, None, self.direct, []]
        with mock.patch.object(sv, '_candidates', return_value=variants) as candidates:
            moves, index, values = sv._best_candidates(self.field, self.costs, 'rounds', params)
        candidates.assert_called_once_with(self.field, self.costs, 'rounds', params)
        self.assertIs(moves, self.direct)
        self.assertEqual(index, 2)
        self.assertEqual(values, [(0, 1097), (2, 1099), (3, 1000)])
        self.assertTrue(all(isinstance(i, int) and isinstance(value, (int, float)) for i, value in values))

    def test_losing_paths_are_released_before_returned_packet_is_sent(self):
        """Пакет удерживает только победителя: проигравшие пути освобождаются ещё в рабочем процессе."""
        references = {}

        def variants(field, costs, kind, param):
            """Создаёт пути внутри метода, оставляя в проверке только слабые ссылки на них."""
            losing = TrackedMoves([[11, ud.LEFT_IVAL], [11, ud.RIGHT_IVAL], [11, ud.LEFT_IVAL]])
            winning = TrackedMoves([[11, ud.LEFT_IVAL]])
            references['losing'] = weakref.ref(losing)
            references['winning'] = weakref.ref(winning)
            return [losing, winning]

        with mock.patch.object(sv, '_candidates', side_effect=variants):
            packet = sv._best_candidates(self.field, self.costs, 'finish', None)
        self.assertIsNone(references['losing']())
        self.assertIs(packet[0], references['winning']())
        self.assertEqual(packet[1:], (1, [(0, 1097), (1, 1099)]))
        del packet
        self.assertIsNone(references['winning']())

    def test_missing_candidates_return_no_path_and_no_scores(self):
        """Не начатые или отсутствующие варианты не превращаются в искусственный пустой ответ."""
        for variants in ([], [None, None]):
            with self.subTest(variants=variants), \
                    mock.patch.object(sv, '_candidates', return_value=variants):
                result = sv._best_candidates(self.field, self.costs, 'finish', None)
            self.assertEqual(result, (None, None, []))

    def test_empty_order_can_be_best_in_ordinary_mode(self):
        """При дорогих ходах допустимый пустой путь выигрывает у полной сборки с отрицательной F."""
        empty = []
        costs = np.full(4, 5000, dtype=int)
        with mock.patch.object(sv, '_candidates', return_value=[self.direct, empty, None]):
            result = sv._best_candidates(self.field, costs, 'finish', None)
        self.assertIs(result[0], empty)
        self.assertEqual(result[1:], (1, [(0, -3900), (1, 1000)]))

    def test_force_rejects_only_partial_candidates(self):
        """Если с -f нет полного пути, возвращается отсутствие победителя, а не частичный ответ."""
        with mock.patch.object(sv, '_force', True), \
                mock.patch.object(sv, '_candidates', return_value=[None, []]):
            result = sv._best_candidates(self.field, self.costs, 'finish', None)
        self.assertEqual(result, (None, None, [(1, -float('inf'))]))

    def test_force_splices_one_or_two_moves_before_returning_the_winner(self):
        """Два полных пути соединяются даже при отрицательной F и при обязательной двухходовой вставке."""
        def moves(text):
            """Преобразует записи «фишка и направление» в обычный ORDER."""
            return [[int(step[:-1]), ud.strdir2int[step[-1]]] for step in text.split()]

        cases = [
            ([[-1, 1, 3], [4, 2, 5]], [0, 7, 501, 2], '4U 2L 1D 4R 2U 1L 4D 2R 1U 4L 5L',
             '1L 3L 5U 2R 3D 5L 2U 3R 5D 2L 3U', '1L 2U 5L'),
            ([[1, 3, -1], [4, 2, 5]], [1, 1, 1, 1], '5U 2R 3D 5L 2U 3R 5D 2L 3U',
             '3R 1R 4U 2L 1D 4R 2U 1L 4D 2R 1U 4L 5L', '3R 2U 5L'),
        ]
        for cells, prices, first, second, expected in cases:
            field, costs = np.array(cells), np.array(prices)
            variants = [[], moves(first), moves(first), moves(first), moves(second), None]
            params = (1, field.size, 0, False, 0)
            with self.subTest(prices=prices), mock.patch.object(sv, '_force', True), \
                    mock.patch.object(sv, '_candidates', return_value=variants):
                order, index, values = sv._best_candidates(field, costs, 'rounds', params)
                self.assertEqual(order, moves(expected))
                self.assertEqual(index, sv.pathsplice.SPLICE_INDEX)
                self.assertIn('склейка', sv._method_name('Поиски', 'rounds', params, index))
                check = ch.check_order(field, costs, order)
                self.assertEqual(check.placed, field.size - 1)
                self.assertEqual(values[:-1], [(i, sv._score(field, costs, v)) for i, v in enumerate(variants)
                                               if v is not None])
                self.assertEqual(values[-1], (index, check.target))
                self.assertGreater(check.target, max(v for _, v in values[:-1]))

    def test_shortcut_in_losing_route_can_win_before_final_polish(self):
        """Сокращение внутри проигравшего пути даёт полную сборку даже при отрицательной F."""
        field = np.array([[1, 3, 5], [4, -1, 2]])
        costs = np.array([0, 3, 501, 2])
        first, second, expected = (
            [[int(step[:-1]), ud.strdir2int[step[-1]]] for step in path.split()]
            for path in ('3D 3U 3D 5L 2U 3R 3L 3R 5D 2L 3U',
                         '2L 2R 4R 4L 2L 5D 3R 1R 1L 2U 5L',
                         '2L 5D 3R 2U 5L'))
        params = (1, field.size, 0, False, 0)
        with mock.patch.object(sv, '_force', True), mock.patch.object(sv, '_candidates', return_value=[first, second]):
            order, index, values = sv._best_candidates(field, costs, 'rounds', params)
        self.assertEqual(order, expected)
        self.assertEqual(index, sv.pathsplice.SHORTCUT_INDEX)
        self.assertEqual(values, [(0, -1016), (1, -2016), (index, -507)])
        self.assertIn('внутри одного пути', sv._method_name('Поиски', 'rounds', params, index))
        checked = ch.check_order(field, costs, order)
        self.assertEqual((checked.placed, checked.cost), (5, 1007))

    def test_splice_skips_duplicates_long_paths_and_reserved_time(self):
        """Склейка начинается только в полном режиме при разных коротких путях и запасе времени."""
        cases = [(False, None, [self.detour, self.direct], 3),
                 (True, None, [self.direct, self.direct.copy()], 3),
                 (True, None, [self.detour, self.direct], 1),
                 (True, 101., [self.detour, self.direct], 3)]
        for force, deadline, variants, limit in cases:
            with self.subTest(force=force, deadline=deadline, limit=limit), \
                    mock.patch.multiple(sv, _force=force, deadline=deadline, reserve=2.), \
                    mock.patch.object(sv, '_candidates', return_value=variants), \
                    mock.patch.object(sv.pathsplice, 'MAX_MOVES', limit), \
                    mock.patch.object(sv.pathsplice.time, 'monotonic', return_value=100.), \
                    mock.patch.object(sv.pathsplice, '_find_join') as search:
                result = sv._best_candidates(self.field, self.costs, 'rounds', (1, 12, 0, False, 0))
                search.assert_not_called()
                self.assertIs(result[0], self.direct)

    def test_splice_rechecks_the_full_board_at_the_join(self):
        """Ложное совпадение хешей не вытесняет штатный полный ответ."""
        variants = [self.direct, self.detour]
        false_join = (0, (0, 0, self.direct, 1, 0))
        with mock.patch.object(sv, '_force', True), mock.patch.object(sv, '_candidates', return_value=variants), \
                mock.patch.object(sv.pathsplice, '_find_join', return_value=false_join):
            result = sv._best_candidates(self.field, self.costs, 'rounds', (1, 12, 0, False, 0))
        self.assertIs(result[0], self.direct)
        self.assertEqual(result[1:], (0, [(0, 1099), (1, 1097)]))

    def test_force_selects_cheapest_complete_path_even_when_score_is_negative(self):
        """Отрицательная F не исключает полный ответ; из полных выбирается наименьшая стоимость."""
        costs = np.full(4, 5000, dtype=int)
        with mock.patch.object(sv, '_force', True), \
                mock.patch.object(sv, '_candidates', return_value=[[], self.detour, self.direct]):
            moves, index, values = sv._best_candidates(self.field, costs, 'finish', None)
        checked = ch.check_order(self.field, costs, moves)
        self.assertEqual((checked.placed, checked.cost, checked.target), (11, 5000, -3900))
        self.assertEqual(index, 2)
        self.assertEqual(values, [(0, -float('inf')), (1, -13900), (2, -3900)])

    def test_equal_scores_keep_first_available_variant(self):
        """Равная F сохраняет исходный приоритет, включая пропуски перед первым пригодным вариантом."""
        costs = np.zeros(4, dtype=int)
        with mock.patch.object(sv, '_candidates', return_value=[None, self.detour, self.direct]):
            moves, index, values = sv._best_candidates(self.field, costs, 'finish', None)
        self.assertIs(moves, self.detour)
        self.assertEqual(index, 1)
        self.assertEqual(values, [(1, 1100), (2, 1100)])

    def test_spawn_serializes_real_finish_and_reduced_multiple_variants(self):
        """Через настоящий spawn передаются пакет реального finish и один путь из нескольких вариантов."""
        costs = np.full(4, 5000, dtype=int)
        with sv.ProcessPoolExecutor(1, sv.multiprocessing.get_context('spawn'),
                                    initializer=initialize_worker, initargs=(True,)) as pool:
            finished, cut = pool.submit(sv._task, None, 0.0, sv.FIRST_START_SHARE,
                                        sv._best_candidates, self.field, costs, 'finish', self.direct).result(timeout=30)
            pid, force, reduced = pool.submit(reduce_fixture, self.field, costs).result(timeout=30)
        self.assertFalse(cut)
        self.assertEqual(finished, (self.direct, 0, [(0, -3900)]))
        self.assertNotEqual(pid, os.getpid())
        self.assertTrue(force)
        self.assertEqual(reduced, (self.direct, 2, [(0, -13900), (2, -3900), (3, -float('inf'))]))
        self.assertEqual(ch.check_order(self.field, costs, reduced[0]).placed, self.field.size-1)


if __name__ == '__main__':
    unittest.main()
