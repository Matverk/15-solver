"""Проверки -f: python -m unittest discover -s tests -p test_force.py"""
import heapq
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


def minimum_cost(field, costs):
    """Независимый перебор малого поля по настоящим ценам перемещений фишек."""
    rows, cols = field.shape
    start = tuple(field.flat)
    goal = tuple(range(1, field.size)) + (E,)
    distance, heap = {start: 0}, [(0, start)]
    while heap:
        cost, state = heapq.heappop(heap)
        if cost != distance[state]:
            continue
        if state == goal:
            return cost
        row, col = divmod(state.index(E), cols)
        for price, (dr, dc) in zip(costs, ((-1, 0), (1, 0), (0, -1), (0, 1))):
            r, c = row - dr, col - dc
            if 0 <= r < rows and 0 <= c < cols:
                following = list(state)
                following[row * cols + col], following[r * cols + c] = following[r * cols + c], E
                following = tuple(following)
                candidate = cost + int(price)
                if candidate < distance.get(following, float('inf')):
                    distance[following] = candidate
                    heapq.heappush(heap, (candidate, following))
    raise ValueError('Тестовое поле нерешаемо')


def worker_solution(field, costs):
    """Задача для проверки передачи режима в процесс с запуском spawn."""
    board = sv.Board(field, costs)
    board.solve_final_block(0, 0)
    return sv._force, board.moves


class ForceSolve(unittest.TestCase):
    def setUp(self):
        self.state = mock.patch.multiple(sv, _force=False, deadline=None, reserve=0.0,
                                         interrupted=False, workers=1, GPU_BEAM=False,
                                         FAST_POLISH=False, answer_method=None)
        self.state.start()
        self.addCleanup(self.state.stop)
        self.field = np.array([[1, 2], [E, 3]])
        self.costs = np.array([1000] * 4)

    def complete(self, field, costs, moves):
        result = ch.check_order(field, costs, moves)
        self.assertEqual(result.placed, field.size - 1)
        return result

    def test_expensive_solution_and_default_mode(self):
        """В обычном режиме выгоднее стоять; -f допускает отрицательную F."""
        self.assertEqual(sv.solve(self.field, self.costs), [])
        result = self.complete(self.field, self.costs, sv.solve(self.field, self.costs, force=True))
        self.assertEqual((result.cost, result.target), (1000, -700))
        self.assertFalse(sv._force)
        self.assertEqual(sv.solve(self.field, self.costs), [])

    def test_cost_and_selection_beyond_int64(self):
        """Цена петли не меняет знак при проверке ORDER, выборе работника и оценке расстояний."""
        fee = 2**63 - 1
        costs = np.array([1, 1, fee, fee])
        field = np.array([[1, E]])
        loop = [[1, ud.RIGHT_IVAL], [1, ud.LEFT_IVAL]]
        checked = ch.check_order(field, costs, loop)
        self.assertEqual((checked.cost, checked.target), (2*fee, 100 - 2*fee))
        self.assertEqual(sv._score(field, costs, loop), checked.target)
        with mock.patch.object(sv, '_candidates', return_value=[loop, []]):
            moves, index, values = sv._rank_candidates(field, costs, 'begin', None)
        self.assertEqual((moves, index, values), ([], 1, [(0, checked.target), (1, 100)]))
        field = np.array([[1, 2, 3], [E, 4, 5]])
        self.assertEqual(sv.full_solve_bounds(field, costs)[0], 2*fee)
        moves = sv.solve(field, costs, force=True)
        self.assertEqual(self.complete(field, costs, moves).cost, 2*fee)
        self.assertEqual(sv.solve(field, costs), [])

    def test_positive_costs_at_exact_search_limit(self):
        """Дорогие ходы не переполняют таблицу A*, а короткий путь с большой границей находится точно."""
        field = np.array([[1, 2, 3], [E, 4, 5]])
        sv._force = True
        self.assertEqual(sv.exact_search(field, [1, 1, 2**31, 1], float('inf')), (None, False))
        self.assertEqual(sv.exact_search(field, [2**30]*4, float('inf')), (None, False))
        costs = [1, 1, 1000, 1]
        moves, done = sv.exact_search(field, costs, float('inf'))
        self.assertTrue(done)
        self.assertEqual(self.complete(field, costs, moves).cost, minimum_cost(field, costs))

    def test_fractional_beam_penalties_fit_int64(self):
        """При дорогих ходах коэффициент 0,1 всё ещё допускает первый уровень узкого луча."""
        field = np.array([[6, 10, 5, 8], [1, 3, 7, 4], [E, 2, 9, 11]])
        board = sv.Board(field, np.full(4, 20_000_000_000, dtype=np.int64))
        with mock.patch.object(sv, 'FAST_BEAM', False):
            self.assertEqual(sv.beam(board, max_width=2, far=0.1, pull=0.25, even=True, levels=1), 1)

    def test_small_fields_match_independent_minimum(self):
        fields = (self.field, np.array([[2, 3], [1, E]]),
                  np.array([[1, E, 3], [4, 2, 5]]), np.array([[4, 1, 2], [E, 5, 3]]))
        for field in fields:
            for costs in (np.array([1, 1, 1, 1]), np.array([4, 0, 250, 3]), np.zeros(4, dtype=int)):
                with self.subTest(field=field.tolist(), costs=costs.tolist()):
                    result = self.complete(field, costs, sv.solve(field, costs, force=True))
                    self.assertEqual(result.cost, minimum_cost(field, costs))

    def test_linear_and_solved_fields(self):
        for field in (np.array([[1, E, 2, 3]]), np.array([[1], [E], [2], [3]])):
            result = self.complete(field, self.costs, sv.solve(field, self.costs, force=True))
            self.assertEqual(result.cost, 2000)
        for field in (np.array([[E]]), np.array([[1, 2], [3, E]])):
            self.assertEqual(sv.solve(field, self.costs, force=True), [])

    def test_unsolvable_rejected_before_search(self):
        for field in (np.array([[2, 1], [3, E]]), np.array([[2, 1, E]])):
            with self.subTest(field=field.tolist()), mock.patch.object(sv, 'Board') as board:
                with self.assertRaises(ValueError):
                    sv.solve(field, self.costs, force=True)
                board.assert_not_called()
                self.assertFalse(sv._force)

    def test_prefix_chooses_cheapest_complete_state(self):
        direct = [[3, ud.LEFT_IVAL]]
        moves = direct + [[3, ud.RIGHT_IVAL], [3, ud.LEFT_IVAL], [3, ud.RIGHT_IVAL]]
        self.assertEqual(sv.best_prefix(self.field, self.costs, moves), [])
        sv._force = True
        self.assertEqual(sv.best_prefix(self.field, self.costs, moves), direct)
        self.assertEqual(sv._score(self.field, self.costs, []), -float('inf'))
        self.assertEqual(sv._score(self.field, self.costs, direct), -700)

    def test_selection_ignores_partial_candidate_with_higher_score(self):
        field = np.arange(1, 13).reshape(3, 4)
        field[-1, -2:] = [E, 11]
        direct = [[11, ud.LEFT_IVAL]]
        detour = direct + [[11, ud.RIGHT_IVAL], [11, ud.LEFT_IVAL]]
        with mock.patch.object(sv, 'exact_search_fits', return_value=False), \
             mock.patch.object(sv, '_solve_general', return_value=(detour, 'Обход', 0.0)), \
             mock.patch.object(sv, '_solve_candidates', return_value=[([], 'Частичный'), (direct, 'Прямой')]):
            moves = sv.solve(field, self.costs, force=True)
        self.assertEqual(moves, direct)
        self.assertEqual(self.complete(field, self.costs, moves).cost, 1000)

    def test_blank_route_bound(self):
        """Направление хода относится к фишке. Граница пути пустой клетки не выше точного оптимума."""
        prices = np.array([0, 4, 2, 7])
        for field, expected in (([[1, 2, 3], [4, 5, E]], 0),
                                ([[4, 1, 3], [2, 5, E]], 22),
                                ([[4, 1, 3], [2, E, 5]], 15)):
            field = np.array(field)
            with self.subTest(field=field.tolist()):
                lower = sv._blank_route_bound(field, prices)
                self.assertEqual(lower, expected)
                self.assertLessEqual(lower, minimum_cost(field, prices))

    def test_full_cost_across_separate_cuts(self):
        """Два оборота пустой клетки в разных местах дают более сильную границу при той же полной сборке."""
        field = np.array([[2, 6, 8, 3, 5], [1, 7, 4, 9, E]])
        order = [(int(s[:-1]), ud.strdir2int[s[-1]]) for s in '9R 4R 7R 6D 2R 1U 6L 7L 8D 3L 4U 9L'.split()]
        for prices in ((1, 1, 1, 1), (0, 5, 7, 2), (2**62, 1, 0, 2**62)):
            costs = np.array(prices)
            with self.subTest(prices=prices):
                checked = ch.check_order(field, costs, order)
                self.assertEqual(checked.placed, field.size - 1)
                self.assertGreater(checked.cost, max(sv.full_solve_bounds(field, costs)[0],
                                                    sv._blank_route_bound(field, costs)))
                self.assertTrue(sv._full_cost_proven(field, costs, checked.cost))
                self.assertFalse(sv._full_cost_proven(field, costs, checked.cost + 1))

    def test_full_bound_early_exit(self):
        """Ранний выход требует полного ответа по границе и обычного плана -f, включая большие цены."""
        field = np.arange(1, 21).reshape(4, 5)
        field[-1, -2:] = [E, 19]
        direct = [[19, ud.LEFT_IVAL]]
        loop = [[14, ud.DOWN_IVAL], [14, ud.UP_IVAL]]
        prices = np.array([2, 3, 5, 7])
        huge = np.array([2**62, 2**62, 3, 5])
        cases = ((True, False, prices, direct, True),
                 (True, False, prices, loop + direct, False),
                 (True, False, prices, [], False),
                 (False, False, prices, direct, False),
                 (True, True, prices, direct, False),
                 # Цена обхода равна 2**64 + 3, а в int64 выглядит как цена прямого хода.
                 (True, False, huge, 2*loop + direct, False))
        for force, all_methods, costs, initial, stop in cases:
            with self.subTest(force=force, all_methods=all_methods, costs=costs, initial=initial), \
                    mock.patch.object(sv, 'all_methods', all_methods), \
                    mock.patch.object(sv, '_solve_general', return_value=(initial, 'Начальная сборка', 0.0)), \
                    mock.patch.object(sv, '_solve_candidates', side_effect=RuntimeError('План запущен')) as candidates:
                if stop:
                    self.assertEqual(sv.solve(field, costs, force=force), direct)
                    candidates.assert_not_called()
                else:
                    with self.assertRaisesRegex(RuntimeError, 'План запущен'):
                        sv.solve(field, costs, force=force)
                    candidates.assert_called_once()

    def test_exact_search_excludes_partial_goals(self):
        field = np.arange(1, 13).reshape(3, 4)
        field[-1, -2:] = [E, 11]
        sv._force = True
        moves, done = sv.exact_search(field, self.costs, 2000)
        self.assertTrue(done)
        self.assertIsNotNone(moves)
        self.assertEqual(self.complete(field, self.costs, moves).cost, 1000)

    def test_exact_zero_direction(self):
        """При фиксированном конце A* возвращает оптимум в исходных ценах и соблюдает строгую границу."""
        field = np.array([[3, 1, 2], [4, E, 5]])
        sv._force = True
        for values in ((0, 3, 2, 7), (6, 0, 0, 4), (0, 2, 5, 1)):
            with self.subTest(values=values):
                costs = np.array(values)
                best = minimum_cost(field, costs)
                for bound in (float('inf'), best + 1, best + 0.25):
                    moves, done = sv.exact_search(field, costs, bound)
                    self.assertTrue(done)
                    self.assertEqual(self.complete(field, costs, moves).cost, best)
                self.assertEqual(sv.exact_search(field, costs, best), (None, True))
        self.assertEqual(sv.exact_search(field, [0, 0, 2, 7], 100), (None, False))
        with mock.patch.object(sv, 'deadline', time.monotonic() - 1):
            self.assertEqual(sv.exact_search(field, [0, 3, 2, 7], 100), (None, False))
        self.assertEqual(sv.exact_search(field, [0, 2**32, 1, 0], float('inf')), (None, False))
        sv._force = False
        self.assertEqual(sv.exact_search(field, [0, 3, 2, 7], 100), (None, False))

    def test_corner_regions_and_tile_numbers(self):
        """Узкую полосу с нарушенным порядком собирает вариант с обходом, номера ходов остаются глобальными."""
        field = np.arange(1, 43).reshape(6, 7)
        field[-1, -1] = E
        self.assertEqual(sv._corner_regions(field), [])
        field[-1, -4:-1] = np.roll(field[-1, -4:-1], 1)
        tight, wider = sv._corner_regions(field)
        self.assertEqual((tight, wider), ((5, 3), (4, 2)))
        sv._force = True
        self.assertEqual(sv._big_variant('corner', field, self.costs, tight), [None])
        moves, = sv._big_variant('corner', field, self.costs, wider)
        self.complete(field, self.costs, moves)
        self.assertTrue(all((tile - 1) // 7 >= 4 and (tile - 1) % 7 >= 2 for tile, _ in moves))
        dispersed = np.arange(1, 16 * 16 + 1).reshape(16, 16)
        dispersed[-1, -1] = E
        dispersed[0, :3] = [2, 3, 1]
        self.assertEqual(sv._corner_regions(dispersed), [])
        dispersed[0, :3] = [1, 2, 3]
        dispersed[-5, -5:-2] = np.roll(dispersed[-5, -5:-2], 1)
        self.assertEqual(sv._corner_regions(dispersed), [])

    def test_two_line_lookahead(self):
        """Обе ориентации доживают до второй пробы. Ходы после отката дают полное исходное поле."""
        field = np.arange(1, 25).reshape(4, 6)
        field[-1, -1] = E
        field[0, :3] = [2, 3, 1]
        sv._force = True
        for start in (field, field.T.copy()):
            if not ch.is_solvable(start):
                start.flat[1], start.flat[2] = int(start.flat[2]), int(start.flat[1])
            with self.subTest(shape=start.shape), mock.patch.object(sv, 'LINE_LOOKAHEAD_SHARE', float('inf')), \
                    mock.patch.object(sv, '_place_boundary_line', wraps=sv._place_boundary_line) as place:
                moves = sv._solve_lines_ahead(start, self.costs, *sv.CONSTRUCT_VARIANTS[0])
                self.complete(start, self.costs, moves)
                first = [args.args for args in place.call_args_list[:6]]
                self.assertEqual({args[3] for args in first[:2]}, {True, False})
                self.assertTrue(any(args[1:3] == (1, 0) for args in first[2:]))
                self.assertTrue(any(args[1:3] == (0, 1) for args in first[2:]))
        with mock.patch.object(sv, 'deadline', time.monotonic() - 1):
            self.assertIsNone(sv._solve_lines_ahead(field, self.costs, *sv.CONSTRUCT_VARIANTS[0]))

    def test_all_candidate_families_complete_partial_paths(self):
        """Проверяется общая граница методов: достройка настоящая, поиск заменён коротким префиксом."""
        sv._force = True
        cases = [('begin', ('beam', {}), '_begin', []), ('far', None, '_far_beams', [[]]),
                 ('greedy', 0, '_greedy_order', []), ('reach', 8, '_reach_beam', [[]]),
                 ('reach_gpu', 8, '_reach_beam', [[]]), ('rounds', (), '_big_variant', [[]]),
                 ('middle', 6, '_big_variant', [[]])]
        for kind, param, method, answer in cases:
            with self.subTest(kind=kind), mock.patch.object(sv, method, return_value=answer):
                found = sv._candidates(self.field, self.costs, kind, param)
                self.assertTrue(found)
                for moves in found:
                    self.complete(self.field, self.costs, moves)

    def test_construction_and_nested_methods_after_soft_deadline(self):
        """Исходный мягкий лимит останавливает поиски, но оставляет достройку поля."""
        field = np.arange(1, 13).reshape(3, 4)
        field[-1, -2:] = [E, 11]
        sv._force = True
        sv.deadline = time.monotonic() - 1
        methods = (lambda: sv.construct(field, self.costs, give_up=True),
                   lambda: sv._greedy_order(field, self.costs, 0),
                   lambda: sv.solve_middle(field, self.costs, 6),
                   lambda: sv.solve_rounds(field, self.costs, start_cells=12))
        for index, method in enumerate(methods):
            with self.subTest(method=index):
                self.complete(field, self.costs, method())
                self.assertTrue(sv._force)
        self.complete(field, self.costs, sv.solve(field, self.costs, force=True))

    def test_spawn_inherits_force(self):
        sv._force = True
        with sv._pool(1) as pool:
            forced, moves = pool.submit(worker_solution, self.field, self.costs).result(timeout=30)
        self.assertTrue(forced)
        self.complete(self.field, self.costs, moves)


class ForceCLI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.input = Path(self.tmp.name) / 'input.txt'
        self.output = Path(self.tmp.name) / 'output.txt'
        self.field = np.array([[1, 2], [E, 3]])
        self.costs = np.array([1000] * 4)
        main.writeout_result(self.input, 200, self.field, self.costs, [])

    def run_main(self, *args):
        return subprocess.run([sys.executable, str(Path(main.__file__)), str(self.input), str(self.output),
                               '--cpu', '-mp', '1', '-t', '0', *args],
                              capture_output=True, text=True, timeout=30)

    def test_aliases_and_saved_score(self):
        for flag in ('-f', '--force'):
            with self.subTest(flag=flag):
                run = self.run_main(flag)
                self.assertEqual(run.returncode, 0, run.stdout)
                field, costs, moves = main.process_input_data(self.output)
                result = ch.check_order(field, costs, moves)
                self.assertEqual((result.placed, result.cost, result.target), (3, 1000, -700))
                self.assertIn('-700', self.output.read_text(encoding='utf-8'))

    def test_without_flag_keeps_partial_solution(self):
        run = self.run_main()
        self.assertEqual(run.returncode, 0, run.stdout)
        field, costs, moves = main.process_input_data(self.output)
        self.assertEqual(len(moves), 0)
        self.assertEqual(ch.check_order(field, costs, moves).target, 200)

    def test_unsolvable_input_does_not_write_output(self):
        main.writeout_result(self.input, 0, np.array([[2, 1], [3, E]]), self.costs, [])
        run = self.run_main('-f')
        self.assertNotEqual(run.returncode, 0)
        self.assertFalse(self.output.exists())

    def test_supplied_order_must_be_complete(self):
        main.writeout_result(self.input, 0, self.field, self.costs, [[1, ud.DOWN_IVAL]])
        self.assertNotEqual(self.run_main('-f').returncode, 0)
        self.assertEqual(self.run_main().returncode, 0)
        main.writeout_result(self.input, -700, self.field, self.costs, [[3, ud.LEFT_IVAL]])
        self.assertEqual(self.run_main('-f').returncode, 0)
        self.assertFalse(self.output.exists())  # исходный режим проверки ORDER не создаёт новый ответ


if __name__ == '__main__':
    unittest.main()
