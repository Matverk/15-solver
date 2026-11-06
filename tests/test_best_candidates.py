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
