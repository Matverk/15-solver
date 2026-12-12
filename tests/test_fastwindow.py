"""Удешевление окон по всему пути: python -m unittest discover -s tests -p test_fastwindow.py"""
import random
import time
import unittest
from unittest import mock

import numpy as np

import checker as ch
import defines as ud
import endsearch
import solver as sv

try:
    import fastwindow as fw
except ImportError:
    fw = None

PRICES = ((1, 1, 1, 1), (0, 6, 1, 3), (0, 0, 3, 8), (1, 2, 700, 500), (5, 0, 0, 0))


def walk(rng, rows, cols, length):
    """Случайные ходы без немедленных возвратов от собранного поля. Возвращает (поле после них, обратный путь к цели)."""
    cells = list(range(1, rows * cols)) + [ud.EMPTY_CELL_VALUE]
    z, last, moves = rows * cols - 1, -1, []
    for _ in range(length):
        y, x = divmod(z, cols)
        options = [(z - dy*cols - dx, d) for d, (dy, dx) in ud.intdir2blank_offset.items()
                   if 0 <= y - dy < rows and 0 <= x - dx < cols and z - dy*cols - dx != last]
        source, direction = rng.choice(options)
        moves.append([cells[source], direction])
        cells[z], cells[source] = cells[source], ud.EMPTY_CELL_VALUE
        z, last = source, z
    back = [[tile, sv.OPPOSITE_DIR[d]] for tile, d in reversed(moves)]
    return np.array(cells).reshape(rows, cols), back


@unittest.skipIf(fw is None, 'нужна numba')
class PathWindows(unittest.TestCase):
    def test_search_matches_python_path(self):
        """Путь, цена и отсутствие замены те же, что у endsearch, в том числе при нулевых ценах и пределе узлов."""
        rng = random.Random(1130)
        found = 0
        for rows, cols in ((4, 5), (3, 7), (6, 6)):
            for prices in PRICES:
                field, moves = walk(rng, rows, cols, 120)
                costs = np.array(prices)
                cost_of = {d: prices[i] for d, i in ud.intdir2costidx.items()}
                for length, start in ((32, 0), (32, 70), (48, 20), (48, 72)):
                    board = ch.apply_order(field, moves[:start])[0]
                    part = moves[start:start + length]
                    target = ch.apply_order(board, part)[0]
                    tiles = target.ravel()
                    labels = np.empty(tiles.size + 1, np.intp)
                    labels[tiles] = np.arange(1, tiles.size + 1)
                    labels[ud.EMPTY_CELL_VALUE] = ud.EMPTY_CELL_VALUE
                    start_labels = labels[board]
                    cost = sum(cost_of[d] for _, d in part)
                    # С запасом цены путь есть почти в каждом окне: сравниваются и сами пути, а не только их отсутствие
                    slack = 2 * max(1, min(prices[0] + prices[1], prices[2] + prices[3])) + 1
                    for ceiling, limit in ((cost, 60), (cost, 3000), (cost + slack, 20_000)):
                        with self.subTest(shape=(rows, cols), prices=prices, start=start, length=length,
                                          ceiling=ceiling, limit=limit):
                            with mock.patch.object(endsearch, 'fastwindow', None):
                                expected = endsearch._cheaper_full_tail(start_labels, costs, ceiling, len(part),
                                                                        float('inf'), node_limit=limit)
                            # Тот же вызов без подмены идёт через cheaper_path и возвращает те же номера фишек
                            self.assertEqual(endsearch._cheaper_full_tail(start_labels, costs, ceiling, len(part),
                                                                          float('inf'), node_limit=limit), expected)
                            cells = start_labels.ravel().astype(np.int64)
                            blank = int(np.flatnonzero(cells < 0)[0])
                            out = np.empty(len(part), np.int8)
                            size, price, visits, _ = fw.search(cells, rows, cols, blank, *prices, ceiling, len(part),
                                                               limit, out)
                            self.assertLessEqual(visits, limit)
                            if expected is None:
                                self.assertEqual(size, -1)
                                continue
                            found += 1
                            self.assertEqual(out[:size].tolist(), [d for _, d in expected])
                            self.assertEqual(price, sum(cost_of[d] for _, d in expected))
                            self.assertLess(price, ceiling)
        self.assertGreater(found, 50)

    def test_tail_search_uses_numba_only_when_it_can(self):
        """Большие цены и отсутствие numba оставляют поиск на Python. Поле не меняется, истёкший срок ничего не ищет."""
        field, moves = walk(random.Random(11), 3, 4, 14)
        before = field.copy()
        units = (1, 1, 1, 1)
        with mock.patch.object(fw, 'search', wraps=fw.search) as search:
            path = endsearch._cheaper_full_tail(field, units, len(moves) + 1, len(moves), float('inf'))
            search.assert_called_once()
            np.testing.assert_array_equal(field, before)
            self.assertEqual(ch.check_order(field, units, path).placed, field.size - 1)
            self.assertIsNone(fw.cheaper_path(field, units, 99, len(moves), time.monotonic() - 1, 1000))
            self.assertIsNone(endsearch._cheaper_full_tail(field, units, 99, len(moves), float('inf'), node_limit=0))
            search.reset_mock()
            huge = (fw.PRICE_LIMIT + 1, 1, 1, 1)
            self.assertIsNotNone(endsearch._cheaper_full_tail(field, huge, 2**70, len(moves), float('inf')))
            with mock.patch.object(endsearch, 'fastwindow', None):
                self.assertEqual(endsearch._cheaper_full_tail(field, units, len(moves) + 1, len(moves), float('inf')),
                                 path)
            search.assert_not_called()
        # Уже собранное поле: путь без ходов дешевле любой положительной цены
        goal = ch.apply_order(field, moves)[0]
        self.assertEqual(fw.cheaper_path(goal, units, 1, 0, float('inf'), 10), [])

    def test_free_tail_matches_python_for_any_portion(self):
        """Свободное окончание на Numba то же, что на Python: и путь, и возврат исходного пути. Размер порции узлов
        на него не влияет, поле не меняется. Последние поля - узкие: там у клеток меньше соседей."""
        rng = random.Random(2211)
        improved = 0
        for rows, cols in ((4, 5), (3, 7), (6, 6), (2, 9), (9, 2)):
            for prices in PRICES + ((40, 1, 1, 40),):
                field, back = walk(rng, rows, cols, 90)
                before = field.copy()
                # Обрезанный путь к цели, тот же с лишним хвостом и пустой путь
                for moves in (back[:40], back[:40] + [[t, sv.OPPOSITE_DIR[d]] for t, d in back[39:34:-1]], []):
                    for depth in (1, endsearch.TAIL_DEPTH):
                        with self.subTest(shape=(rows, cols), prices=prices, length=len(moves), depth=depth):
                            with mock.patch.object(endsearch, 'fastwindow', None):
                                expected = endsearch.improve_tail(field, prices, moves, None, depth)
                            for portion in (1, 7, fw.TAIL_CALL_NODES):
                                with mock.patch.object(fw, 'TAIL_CALL_NODES', portion):
                                    answer = endsearch.improve_tail(field, prices, moves, None, depth)
                                self.assertEqual(answer, expected)
                                self.assertEqual(answer is moves, expected is moves)
                            self.assertTrue(all(type(t) is int and type(d) is int for t, d in answer))
                            improved += expected is not moves
                np.testing.assert_array_equal(field, before)
        self.assertGreater(improved, 30)

    def test_free_tail_respects_deadline_and_falls_back_to_python(self):
        """Срок между порциями останавливает перебор с уже найденным хвостом. Без numba и при больших ценах
        окончание ищет Python."""
        field = np.array([[1, 2, 3], [ud.EMPTY_CELL_VALUE, 4, 5]])
        free = (0, 0, 0, 0)
        clock = mock.Mock(side_effect=(0.0, 0.0, 2.0))
        with mock.patch.object(fw, 'TAIL_CALL_NODES', 10), mock.patch.object(fw.time, 'monotonic', clock), \
                mock.patch.object(fw, 'search_tail', wraps=fw.search_tail) as search:
            moves = endsearch.improve_tail(field, free, [], until=1.0, depth=22)
        search.assert_called_once()
        self.assertEqual(clock.call_count, 3)
        self.assertEqual(ch.check_order(field, free, moves).target, ud.TILE_REWARD * (field.size - 1))
        self.assertIsNone(fw.better_tail(field.ravel().tolist(), field.shape, 10**6, free, 12, None))
        huge = (fw.PRICE_LIMIT + 1, 0, 0, 0)
        with mock.patch.object(fw, 'better_tail') as fast:
            self.assertEqual(endsearch.improve_tail(field, huge, []), moves)
            with mock.patch.object(endsearch, 'fastwindow', None):
                self.assertEqual(endsearch.improve_tail(field, free, []), moves)
            fast.assert_not_called()

    def test_improvement_keeps_final_field_and_lowers_cost(self):
        """По всему пути, а не только у конца, находятся замены. Конечное поле и номера фишек проверяет checker."""
        rng = random.Random(30)
        with mock.patch.multiple(fw, MAX_NODES=20_000, START_NODES=20_000):
            for rows, cols in ((4, 5), (5, 8)):
                for prices in PRICES:
                    with self.subTest(shape=(rows, cols), prices=prices):
                        field, moves = walk(rng, rows, cols, 600)
                        before = ch.check_order(field, prices, moves)
                        result = fw.improve_windows(field, np.array(prices), moves)
                        after = ch.check_order(field, prices, result)
                        self.assertIsNot(result, moves)
                        np.testing.assert_array_equal(after.final_field, before.final_field)
                        self.assertEqual(after.placed, field.size - 1)
                        self.assertLess(after.cost, before.cost)
                        self.assertTrue(all(type(t) is int and type(d) is int for t, d in result))

    def test_chunks_cover_path_on_window_grid(self):
        """Куски покрывают путь по порядку, начинаются на сетке окон и не длиннее полутора THREAD_CHUNK_MOVES;
        сдвинутые границы не совпадают с обычными. Путь короче двух кусков и один поток - один кусок."""
        for size, threads in ((10**6, 8), (100_000, 8), (370_000, 4), (9000, 3)):
            cuts = []
            for shifted in (False, True):
                bounds = fw._bounds(size, threads, shifted)
                cuts.append(set(bounds[1:-1]))
                with self.subTest(size=size, threads=threads, shifted=shifted):
                    self.assertEqual((bounds[0], bounds[-1]), (0, size))
                    self.assertTrue(all(a < b for a, b in zip(bounds, bounds[1:])))
                    self.assertTrue(all(b % fw.THREAD_GRID == 0 for b in bounds[:-1]))
                    self.assertGreater(len(bounds), 2)
                    self.assertLess(max(b - a for a, b in zip(bounds, bounds[1:])), 1.5 * fw.THREAD_CHUNK_MOVES)
            self.assertTrue(cuts[0].isdisjoint(cuts[1]))
        for size, threads in ((2 * fw.THREAD_CHUNK_MOVES - 1, 8), (10**6, 1)):
            for shifted in (False, True):
                self.assertEqual(fw._bounds(size, threads, shifted), [0, size])

    def test_threads_keep_final_field_and_lower_cost(self):
        """Проход кусками в потоках сохраняет конечное поле и номера фишек и удешевляет путь, полный и частичный."""
        rng = random.Random(31)
        with mock.patch.multiple(fw, MAX_NODES=20_000, START_NODES=20_000, THREAD_CHUNK_MOVES=96), \
                mock.patch.object(fw, '_chunked_sweep', wraps=fw._chunked_sweep) as chunked:
            for prices in PRICES:
                field, moves = walk(rng, 5, 8, 1500)
                for name, path in (('полный', moves), ('частичный', moves[:-41])):
                    with self.subTest(name, prices=prices):
                        before = ch.check_order(field, prices, path)
                        result = fw.improve_windows(field, np.array(prices), path, None,
                                                    endsearch.improve_closed_loops, threads=3)
                        after = ch.check_order(field, prices, result)
                        np.testing.assert_array_equal(after.final_field, before.final_field)
                        self.assertEqual(after.target - before.target, before.cost - after.cost)
                        self.assertLess(after.cost, before.cost)
        self.assertGreater(chunked.call_count, len(PRICES))

    def test_partial_path_keeps_final_field_and_raises_score(self):
        """Частичный путь удешевляется так же: фишки и пустая клетка в конце на тех же местах, F растёт на экономию."""
        rng = random.Random(47)
        with mock.patch.multiple(fw, MAX_NODES=20_000, START_NODES=20_000):
            for prices in PRICES:
                # Обрезанный путь к цели и путь от цели: у второго пустая клетка не в углу
                field, moves = walk(rng, 5, 8, 600)
                goal = ch.apply_order(field, moves)[0]
                back = [[tile, sv.OPPOSITE_DIR[d]] for tile, d in reversed(moves)]
                for name, start, path in (('обрезанный', field, moves[:-37]), ('от цели', goal, back)):
                    with self.subTest(name, prices=prices):
                        before = ch.check_order(start, prices, path)
                        self.assertLess(before.placed, field.size - 1)
                        result = fw.improve_windows(start, np.array(prices), path, None, endsearch.improve_closed_loops)
                        after = ch.check_order(start, prices, result)
                        np.testing.assert_array_equal(after.final_field, before.final_field)
                        self.assertEqual(after.target - before.target, before.cost - after.cost)
                        self.assertGreater(after.target, before.target)

    def test_returns_same_path_when_there_is_nothing_to_do(self):
        """Пустой или короткий путь, истёкший срок, линейка и неподходящие цены не меняют ответ."""
        field, moves = walk(random.Random(5), 4, 5, 200)
        units = np.ones(4, dtype=int)
        line = np.array([[1, 2, ud.EMPTY_CELL_VALUE, 3]])
        for name, args in (
                ('нет ходов', (field, units, [])),
                ('два хода', (field, units, moves[:2])),
                ('срок вышел', (field, units, moves, time.monotonic() - 1)),
                ('нулевые цены', (field, np.zeros(4, dtype=int), moves)),
                ('цены вне int64', (field, np.array([2**62, 1, 1, 1], dtype=object), moves)),
                ('линейка', (line, units, [[3, ud.LEFT_IVAL]] * 3))):
            with self.subTest(name), mock.patch.object(fw, 'search') as search:
                self.assertIs(fw.improve_windows(*args), args[2])
                search.assert_not_called()
        # Доказанно кратчайший путь: границы окон равны цене, замены нет
        direct_field, direct = walk(random.Random(1), 4, 5, 3)
        self.assertIs(fw.improve_windows(direct_field, units, direct), direct)

    def test_unconfirmed_replacement_keeps_answer(self):
        """Если новый путь не подтверждён, остаётся прежний ответ с предупреждением, а решение не прерывается."""
        field, moves = walk(random.Random(9), 4, 5, 100)
        for broken in (lambda dirs: dirs[2:], lambda dirs: dirs):      # другое поле; то же поле, но неверная экономия
            def sweep(cells, blank, dirs, *args):
                """Возвращает заведомо неверный результат прохода."""
                return broken(dirs), 1, False
            with mock.patch.object(fw, '_sweep', side_effect=sweep), mock.patch.object(fw, 'SECONDS', 0.2), \
                    self.assertWarnsRegex(RuntimeWarning, 'не подтвердилось'):
                self.assertIs(fw.improve_windows(field, np.ones(4, dtype=int), moves), moves)

    def test_node_limit_follows_measured_speed_and_deadline(self):
        """Один перебор не рассчитан дольше CALL_SECONDS и остатка срока, короткий счёт скорость не задаёт."""
        pace = fw._Pace()
        self.assertEqual(pace.limit(10**9, 10), int(fw.FIRST_PACE * fw.CALL_SECONDS))
        pace.add(10**6, fw.PACE_SECONDS / 2)
        self.assertEqual(pace.limit(10**9, 10), int(fw.FIRST_PACE * fw.CALL_SECONDS))
        pace.add(10**6, fw.PACE_SECONDS / 2)
        speed = 2 * 10**6 / fw.PACE_SECONDS
        self.assertEqual(pace.limit(10**12, 10), int(speed * fw.CALL_SECONDS))
        self.assertEqual(pace.limit(10**12, 0.1), int(speed * 0.1))
        self.assertEqual(pace.limit(10**12, 0.0), fw.CALL_NODES)
        self.assertEqual(pace.limit(5000, 10), 5000)

    def test_windows_are_not_searched_again_with_the_same_limit(self):
        """Окно без замены проверяется снова только с заметно большим пределом, перебранное целиком - никогда."""
        field, moves = walk(random.Random(9), 5, 6, 300)
        cells = field.ravel().astype(np.int64)
        blank = int(np.flatnonzero(cells < 0)[0])
        prices = [0, 1, 1, 1, 1]
        pace = mock.Mock()
        pace.limit.side_effect = lambda nodes, left: nodes
        tried = {}

        def sweep(dirs, nodes):
            """Возвращает результат прохода и пределы узлов всех его переборов."""
            with mock.patch.object(fw, 'search', wraps=fw.search) as search:
                result = fw._sweep(cells.copy(), blank, dirs, 6, prices, nodes, float('inf'), pace, tried)
            return result, [call.args[-2] for call in search.call_args_list]

        dirs, saved = np.array([d for _, d in moves], np.int8), 1
        while saved:
            (dirs, saved, limited), _ = sweep(dirs, 300)
        self.assertTrue(limited)
        cut = sum(limit == 300 for limit in tried.values())
        self.assertGreater(cut, 0)
        self.assertIn(fw.EXHAUSTED, tried.values())
        for nodes in (300, 100, 599):
            (same, saved, limited), calls = sweep(dirs, nodes)
            self.assertIs(same, dirs)
            self.assertEqual((saved, limited, calls), (0, True, []))
        (_, _, _), calls = sweep(dirs, 600)
        self.assertEqual(set(calls), {600})
        self.assertLessEqual(len(calls), cut + 1)      # плюс окно, изменившееся после найденной замены

    def test_reorder_alternates_with_windows(self):
        """Перестановка обходов идёт после каждого прохода, и вместе способы дают не меньше, чем одни окна."""
        field, moves = walk(random.Random(30), 6, 7, 900)
        costs = np.array([3, 1, 2, 5])
        before = ch.check_order(field, costs, moves)
        orders = []

        def reorder(f, c, order, until):
            """Запоминает пути, переданные перестановке."""
            orders.append(order)
            return endsearch.improve_closed_loops(f, c, order, until)

        with mock.patch.multiple(fw, MAX_NODES=5000, START_NODES=5000):
            alone = ch.check_order(field, costs, fw.improve_windows(field, costs, moves))
            result = fw.improve_windows(field, costs, moves, None, reorder)
        after = ch.check_order(field, costs, result)
        np.testing.assert_array_equal(after.final_field, before.final_field)
        self.assertLess(after.cost, alone.cost)
        self.assertGreater(len(orders), 1)
        prices = [ch.check_order(field, costs, order).cost for order in orders]
        self.assertEqual(prices, sorted(prices, reverse=True))
        with mock.patch.object(fw, '_sweep', side_effect=lambda cells, blank, dirs, *args: (dirs, 0, False)), \
                self.assertWarnsRegex(RuntimeWarning, 'не подтвердилось'):
            # Ходы допустимы, но путь кончается другим полем
            self.assertIs(fw.improve_windows(field, costs, moves, None, lambda f, c, order, until:
                                             order[:-2] if len(order) == len(moves) else order), moves)

    def test_deadline_stops_sweep_and_keeps_found_savings(self):
        """Срок проверяется перед каждым окном. Замены до него остаются, проходы после него не начинаются."""
        field, moves = walk(random.Random(30), 5, 8, 600)
        costs = np.ones(4, dtype=int)
        before = ch.check_order(field, costs, moves)
        real, calls, now = fw.search, [], [100.0]

        def search(*args):
            """После двадцатого окна срок истекает."""
            calls.append(args)
            if len(calls) == 20:
                now[0] = 200.0
            return real(*args)

        with mock.patch.object(fw.time, 'monotonic', side_effect=lambda: now[0]), \
                mock.patch.object(fw, 'search', side_effect=search):
            result = fw.improve_windows(field, costs, moves, 110.0)
        self.assertEqual(len(calls), 20)
        after = ch.check_order(field, costs, result)
        self.assertEqual(after.placed, field.size - 1)
        self.assertLess(after.cost, before.cost)

    def test_solve_runs_windows_last_and_only_when_useful(self):
        """Этап идёт после пересборки внешнего ответа и записывается, только если повысил F."""
        field, moves = walk(random.Random(77), 4, 5, 60)
        fees = np.array([2, 3, 7, 5])
        order = []

        def rebuild(f, c, m, until):
            order.append('rebuild')
            return m

        def windows(f, c, m, until, reorder, threads):
            order.append('windows')
            self.assertIs(reorder, endsearch.improve_closed_loops)
            self.assertEqual(threads, 3)
            return m[:]

        with mock.patch.multiple(sv, deadline=None, workers=3), mock.patch.object(sv, '_solve', return_value=moves), \
                mock.patch.object(sv, '_rebuild_answer', side_effect=rebuild), \
                mock.patch.object(fw, 'improve_windows', side_effect=windows) as improve, \
                mock.patch.object(fw, 'warm') as warm:
            self.assertEqual(sv.solve(field, fees, force=True), moves)
            self.assertEqual(order, ['rebuild', 'windows'])
            self.assertEqual(sv.answer_improvements, (sv.STAGE_PATH_WINDOWS,))
            warm.assert_called_once_with()
            improve.side_effect = lambda f, c, m, until, reorder, threads: m
            sv.solve(field, fees, force=True)
            self.assertEqual(sv.answer_improvements, ())
            for options in ({'rounds': False}, {'missing': True}):
                improve.reset_mock()
                warm.reset_mock()
                with self.subTest(options=options), \
                        mock.patch.object(sv, 'fastwindow', None if options.pop('missing', False) else fw):
                    sv.solve(field, fees, force=True, **options)
                    improve.assert_not_called()
                    warm.assert_not_called()

    def test_proven_and_exact_answers_skip_windows(self):
        """Доказанно дешёвый ответ и поле точного поиска не тратят время на этап."""
        field = np.arange(1, 21).reshape(4, 5)
        field[-1, -4:] = [ud.EMPTY_CELL_VALUE, 17, 18, 19]
        direct = [[tile, ud.LEFT_IVAL] for tile in (17, 18, 19)]
        fees = np.array([2, 3, 7, 5])
        self.assertEqual(ch.check_order(field, fees, direct).placed, field.size - 1)
        with mock.patch.object(fw, 'improve_windows') as improve:
            self.assertIs(sv._window_answer(field, fees, direct), direct)
            improve.assert_not_called()
            # Граница относится к полной сборке: частичный путь той же цены проверяется
            partial = direct[:1]
            price = ch.check_order(field, fees, partial).cost
            with mock.patch.object(sv, '_full_cost_proven', return_value=True) as proven:
                self.assertIs(sv._window_answer(field, fees, partial), improve.return_value)
            proven.assert_called_once_with(field, fees, price)
            improve.assert_called_once()
        small, path = walk(random.Random(4), 4, 4, 20)
        with mock.patch.multiple(sv, deadline=None), mock.patch.object(sv, '_solve', return_value=path), \
                mock.patch.object(sv, '_window_answer') as stage, mock.patch.object(fw, 'warm') as warm:
            sv.solve(small, fees, force=True)
            stage.assert_not_called()
            warm.assert_not_called()


if __name__ == '__main__':
    unittest.main()
