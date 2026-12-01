"""Проверки единственного плана, обратной доводки и поиска окончаний пути."""
from concurrent.futures import Future
from itertools import chain, repeat
import random
import time
import unittest
from unittest import mock

import numpy as np

import axispath
import checker as ch
import defines as ud
import endsearch
import solver as sv


def wander(rows, cols, steps, seed):
    """Случайные ходы без немедленных возвратов от собранного поля. Возвращает (поле после них, обратный путь к цели)."""
    rng = random.Random(seed)
    cells = list(range(1, rows * cols)) + [ud.EMPTY_CELL_VALUE]
    blank, last, moves = rows * cols - 1, -1, []
    for _ in range(steps):
        y, x = divmod(blank, cols)
        options = [(blank - dy*cols - dx, d) for d, (dy, dx) in ud.intdir2blank_offset.items()
                   if 0 <= y - dy < rows and 0 <= x - dx < cols and blank - dy*cols - dx != last]
        source, direction = rng.choice(options)
        moves.append([cells[source], sv.OPPOSITE_DIR[direction]])
        cells[blank], cells[source] = cells[source], ud.EMPTY_CELL_VALUE
        blank, last = source, blank
    return np.array(cells).reshape(rows, cols), moves[::-1]


class LongWindowTests(unittest.TestCase):
    def setUp(self):
        """Изолирует настройки решателя; задачи процессов выполняются по очереди в этом процессе."""
        state = mock.patch.multiple(sv, _force=True, deadline=None, reserve=0.0, interrupted=False, progress=None,
                                    workers=3, GPU_BEAM=False)
        state.start()
        self.addCleanup(state.stop)

    @staticmethod
    def serial(field, costs, tasks, pool, heading):
        """Выполняет задачи по очереди и проверяет, что у каждой есть окна по возрастанию начала."""
        results = []
        for _, func, args in tasks:
            assert func is sv._long_window_paths and args[1] == sorted(args[1]), 'неверная задача'
            results.append(func(field, costs, *args))
        return results

    def test_beam_reaches_any_arrangement_with_same_moves(self):
        """Поиск к заданному расположению приходит точно в него, ходы NumPy и Numba одинаковы."""
        for shape in ((4, 5), (5, 5), (3, 6)):
            board, moves = wander(*shape, 150, sum(shape))
            target = ch.apply_order(board, moves[:80])[0]
            answers = []
            for fast in (False, True):
                if fast and sv.fastbeam is None:
                    continue
                with self.subTest(shape=shape, fast=fast), mock.patch.object(sv, 'FAST_BEAM', fast):
                    path = sv._beam_window(board, target, moves[:80])
                    np.testing.assert_array_equal(ch.apply_order(board, path)[0], target)
                    self.assertLess(len(path), 80)
                    answers.append(path)
            self.assertTrue(all(path == answers[0] for path in answers))

    def test_window_without_shorter_path_is_left(self):
        """Кратчайший путь не заменяется: луч делает меньше ходов, чем длина окна, и цели не достигает."""
        board = np.array([[1, 2, 3], [4, -1, 5]])
        moves = [[5, ud.LEFT_IVAL]]
        target = ch.apply_order(board, moves)[0]
        self.assertIsNone(sv._beam_window(board, target, moves))
        self.assertEqual(sv._long_window_paths(board, np.ones(4, dtype=int), moves, [0], 1), [])

    def test_windows_shorten_only_the_tail_and_keep_the_field(self):
        """Замены находятся в конце пути, начало не меняется, конечное поле прежнее при любом числе процессов."""
        field, moves = wander(5, 6, 500, 17)
        costs = np.array([2, 3, 7, 5])
        before = ch.check_order(field, costs, moves)
        answers = []
        for workers in (1, 3):
            with mock.patch.multiple(sv, workers=workers, LONG_WINDOW_SUFFIX=200, LONG_WINDOW_WIDTH=300), \
                    mock.patch.object(sv, '_run', side_effect=self.serial) as run:
                result = sv._improve_long_windows(field, costs, moves, 'пул')
            self.assertEqual({len(call.args[2]) for call in run.call_args_list}, {workers})
            after = ch.check_order(field, costs, result)
            self.assertEqual(after.placed, field.size - 1)
            self.assertLess(after.cost, before.cost)
            self.assertEqual(result[:300], moves[:300])
            answers.append(result)
        self.assertEqual(answers[0], answers[1])

    def test_unchanged_answer_is_returned_as_is(self):
        """Короткий или неполный путь, отказ пула и отсутствие замен возвращают исходный объект."""
        field, moves = wander(5, 6, 300, 4)
        units = np.ones(4, dtype=int)
        with mock.patch.object(sv, '_run') as run:
            partial = moves[:-1]
            self.assertIs(sv._improve_long_windows(field, units, partial, 'пул'), partial)
            near, short = wander(5, 6, 50, 4)
            self.assertIs(sv._improve_long_windows(near, units, short, 'пул'), short)
            run.assert_not_called()
        for effect in ({'return_value': [None, [], None]}, {'side_effect': RuntimeError('Пул закрыт')}):
            with self.subTest(effect=effect), mock.patch.object(sv, '_run', **effect) as run:
                self.assertIs(sv._improve_long_windows(field, units, moves, 'пул'), moves)
                self.assertEqual(run.call_count, len(sv.LONG_WINDOW_LENGTHS))

    def test_stage_needs_big_field_pool_and_time(self):
        """Этап идёт после доводки только с -f и пулом на большом поле, если до предела достаточно времени."""
        field, moves = wander(5, 6, 60, 6)
        units = np.ones(4, dtype=int)
        for name, cells, options, seconds, expected in (
                ('подходит', 30, {}, None, True), ('малое поле', 31, {}, None, False),
                ('без -f', 30, {'force': False}, None, False), ('один процесс', 30, {'workers': 1}, None, False),
                ('мало времени', 30, {}, 60, False), ('много времени', 30, {}, 1000, True)):
            options = dict(options)
            deadline = None if seconds is None else time.monotonic() + seconds
            with self.subTest(name), \
                    mock.patch.multiple(sv, workers=options.pop('workers', 2), deadline=deadline,
                                        LONG_WINDOW_MIN_CELLS=cells), \
                    mock.patch.object(sv, '_pool'), mock.patch.object(sv, '_solve_general',
                                                                      return_value=(moves, 'Сборка', 0.0)), \
                    mock.patch.object(sv, '_solve_candidates', side_effect=lambda *a, **k: []), \
                    mock.patch.object(sv, '_polish_answer', side_effect=lambda f, c, m, name, *a: (m, name)), \
                    mock.patch.object(sv, '_finish_answer', side_effect=lambda f, c, m, *a: m), \
                    mock.patch.object(sv, '_improve_long_windows', side_effect=lambda f, c, m, pool: m[:]) as stage:
                sv.solve(field, units, **{'force': True, **options})
                self.assertEqual(stage.called, expected)
                self.assertEqual(sv.answer_improvements, (sv.STAGE_LONG_WINDOWS,) if expected else ())

    def test_last_stages_repeat_only_after_found_window(self):
        """Путь, доведённый в процессе, снова проходит последние этапы только после замены длинного окна."""
        field, moves = wander(5, 6, 60, 6)
        units = np.ones(4, dtype=int)
        stages = [sv.STAGE_REBUILD]

        def finish(f, c, m, until, improvements):
            """Повторно отмечает этап, который уже улучшил путь в рабочем процессе."""
            improvements.append(sv.STAGE_REBUILD)
            return m

        for found in (False, True):
            with self.subTest(found=found), mock.patch.object(sv, 'LONG_WINDOW_MIN_CELLS', 30),                     mock.patch.object(sv, '_pool'), mock.patch.object(sv, '_solve_general',
                                                                      return_value=(moves, 'Сборка', 0.0)),                     mock.patch.object(sv, '_solve_candidates', side_effect=lambda *a, **k: []),                     mock.patch.object(sv, '_finalists', side_effect=lambda f, c, m, name, paths: [(m, name)] * 2),                     mock.patch.object(sv, '_polish_finalists', return_value=(moves, 'Сборка', stages)),                     mock.patch.object(sv, '_improve_long_windows',
                                      side_effect=lambda f, c, m, pool: m[:] if found else m),                     mock.patch.object(sv, '_finish_answer', side_effect=finish) as last:
                sv.solve(field, units, force=True)
                self.assertEqual(last.call_count, found)
                expected = (sv.STAGE_REBUILD, sv.STAGE_LONG_WINDOWS) if found else (sv.STAGE_REBUILD,)
                self.assertEqual(sv.answer_improvements, expected)


class EndSearchTests(unittest.TestCase):
    def test_closed_loops_preserve_tiles_and_only_accept_a_saving(self):
        # Из клетки 4 первый обход идёт влево, второй вправо. Перестановка
        # убирает ребро 5→4 вместе с обратным, если обходы коммутируют.
        field = np.array([[1, 2, 3], [4, 5, -1], [6, 7, 8]])
        dirs = {1: ud.LEFT_IVAL, -1: ud.RIGHT_IVAL, 3: ud.UP_IVAL, -3: ud.DOWN_IVAL}
        for second, costs, gain in (
                ([5, 8, 7, 4], [2, 3, 5, 0], 5),
                ([5, 8, 7, 4], [2, 3, 0, 0], 0),
                ([5, 2, 1, 4], [2, 3, 5, 0], 0)):
            with self.subTest(second=second, costs=costs):
                path = [5, 4, 3, 0, 1, 4] + second
                cells = field.ravel().tolist()
                moves = []
                for src, dst in zip(path, path[1:]):
                    moves.append([cells[dst], dirs[dst - src]])
                    cells[src], cells[dst] = cells[dst], cells[src]
                self.assertIs(endsearch.improve_closed_loops(field, costs, moves, 0), moves)
                result = endsearch.improve_closed_loops(field, costs, moves)
                before = ch.check_order(field, costs, moves)
                after = ch.check_order(field, costs, result)
                np.testing.assert_array_equal(after.final_field, before.final_field)
                self.assertEqual(before.cost - after.cost, gain)
                if not gain:
                    self.assertIs(result, moves)

    def test_forced_plan_compares_finished_paths_at_original_prices(self):
        """Неполный или более дорогой кандидат сохраняет начальный путь; дешёвый полный его заменяет."""
        f = np.arange(1, 21).reshape(4, 5)
        f[-1, -2:] = [ud.EMPTY_CELL_VALUE, 19]
        costs = np.array([0, 6, 3, 1])
        direct = [[19, ud.LEFT_IVAL]]
        loop = [[14, ud.DOWN_IVAL], [14, ud.UP_IVAL]]
        old = loop+direct
        for alternative, expected in (([],old),(loop+old,old),(direct,direct)):
            def search(field, fees, *args, search_costs, long_budget, short_winner):
                """Отделяет средние цены поиска от исходной оценки возвращаемого кандидата."""
                np.testing.assert_array_equal(fees, costs)
                self.assertEqual(search_costs.tolist(), [3, 3, 3, 3])
                self.assertFalse(long_budget)
                return [(alternative,'Поиск')]
            progress = mock.Mock()
            with self.subTest(path=alternative), mock.patch.multiple(sv, workers=1, interrupted=False,
                                                                    deadline=None, progress=progress), \
                 mock.patch.object(sv, '_solve_general', return_value=(old,'Первый',0)), \
                 mock.patch.object(sv, '_solve_candidates', side_effect=search) as searches, \
                 mock.patch.object(sv, '_run_candidate_plan') as repeat, \
                 mock.patch.object(sv, '_final_polish', side_effect=lambda f,c,m,stages:m), \
                 mock.patch.object(sv, '_reverse_polish', side_effect=lambda f,c,m:m), \
                 mock.patch.object(sv.columnorder, 'improve_tail', wraps=sv.columnorder.improve_tail) as ending, \
                 mock.patch.object(endsearch, 'improve_full_tail', wraps=endsearch.improve_full_tail) as full_tail, \
                 mock.patch.object(endsearch, 'improve_inner_windows', wraps=endsearch.improve_inner_windows) as inner:
                result = sv.solve(f, costs, force=True)
                # Выбор между кандидатами проверяется до доводки, которая сама убирает петлю из победителя.
                ending.assert_called_once()
                self.assertEqual(ending.call_args.args[2], expected)
                full_tail.assert_called_once()
                self.assertEqual(full_tail.call_args.args[2], direct)
                inner.assert_called_once()
                self.assertEqual(inner.call_args.args[2], direct)
                titles = [sv.STAGE_COLUMN_ORDER, sv.STAGE_FULL_TAIL, sv.STAGE_INNER_WINDOWS]
                self.assertEqual([call.args for call in progress.call_args_list if call.args[0] in titles],
                                 [(title, True) for title in titles])
                checked = ch.check_order(f, costs, result)
                self.assertEqual(checked.placed, f.size - 1)
                self.assertEqual(checked.cost, ch.check_order(f, costs, direct).cost)
                searches.assert_called_once()
                repeat.assert_not_called()

    def test_plan_keeps_delivered_answer_when_time_runs_out(self):
        """При истечении срока полученный полный кандидат участвует в выборе по исходным ценам."""
        field = np.arange(1, 21).reshape(4, 5)
        field[-1, -2:] = [ud.EMPTY_CELL_VALUE, 19]
        fees = np.array([0, 6, 3, 1])
        direct = [[19, ud.LEFT_IVAL]]
        initial = [[14, ud.DOWN_IVAL], [14, ud.UP_IVAL]] + direct

        def search(board, prices, *args, search_costs, long_budget, short_winner, keep):
            """Доставляет готовый ответ единственного плана после истечения общего срока."""
            self.assertEqual(keep, sv.workers)
            np.testing.assert_array_equal(prices, fees)
            np.testing.assert_array_equal(search_costs, [3, 3, 3, 3])
            self.assertTrue(long_budget)
            sv.deadline = time.monotonic() - 1
            sv.interrupted = True
            return [(direct, 'Основной')]

        with mock.patch.multiple(sv, workers=2, deadline=time.monotonic()+1800, interrupted=False), \
                mock.patch.object(sv, '_pool'), mock.patch.object(sv, '_solve_candidates', side_effect=search), \
                mock.patch.object(sv, '_solve_general', return_value=(initial, 'Первый', 0)), \
                mock.patch.object(sv, '_run_candidate_plan', side_effect=AssertionError('Запущен осевой повтор')):
            result = sv.solve(field, fees, force=True)
            self.assertEqual(result, direct)
            self.assertEqual(sv.answer_method, 'Основной')

    def test_primary_polish_error_closes_pool_without_retry(self):
        """Ошибка доводки закрывает пул, доходит до вызывающего solve и не запускает план заново."""
        field = np.arange(1, 21).reshape(4, 5)
        field[-1, -2:] = [ud.EMPTY_CELL_VALUE, 19]
        fees = np.array([0, 6, 3, 1])
        direct = [[19, ud.LEFT_IVAL]]
        initial = [[14, ud.DOWN_IVAL], [14, ud.UP_IVAL]] + direct
        plan = [('Первый', 'begin', ('beam', {}))]

        def search(field, prices, full, rounds, pool, *args, search_costs, long_budget, short_winner, keep):
            """Выполняет одну задачу настоящим планировщиком с раздельными ценами поиска и оценки."""
            return sv._run_candidate_plan(field, search_costs, plan, pool, score_costs=prices)

        for error in (MemoryError(), TimeoutError(), KeyboardInterrupt()):
            ready = Future()
            ready.set_result(((direct, 0, [(0, sv._score(field, fees, direct))]), False))
            pool = mock.Mock()
            pool.submit.return_value = ready
            with self.subTest(error=type(error).__name__), \
                    mock.patch.multiple(sv, workers=2, deadline=time.monotonic()+1800, interrupted=False), \
                    mock.patch.object(sv, '_pool', return_value=pool), mock.patch.object(sv, '_stop') as stop, \
                    mock.patch.object(sv, '_solve_general', return_value=(initial, 'Первый', 0)), \
                    mock.patch.object(sv, '_solve_candidates', side_effect=search) as searches, \
                    mock.patch.object(sv, '_final_polish', side_effect=error) as polish:
                with self.assertRaises(type(error)) as failure:
                    sv.solve(field, fees, force=True)
                self.assertIs(failure.exception, error)
                searches.assert_called_once()
                polish.assert_called_once()
                stop.assert_not_called()
                pool.shutdown.assert_called_once_with(cancel_futures=True)

    def test_reverse_polish_maps_prices_moves_and_endpoint(self):
        """Обратный поиск стартует в настоящем конце; восстановленный путь пересчитывается в исходных ценах."""
        f = np.array([[1, 2, 3], [4, ud.EMPTY_CELL_VALUE, 5]])
        fees = np.array([2, 7, 0, 4])
        direct = [[5, ud.LEFT_IVAL]]
        original = [[2, ud.DOWN_IVAL], [2, ud.UP_IVAL]] + direct
        def replacement(end, prices, moves, *args):
            self.assertEqual(prices.tolist(), [7,2,4,0])
            np.testing.assert_array_equal(ch.check_order(end,prices,moves).final_field, f)
            return [[5,ud.RIGHT_IVAL]]
        with mock.patch.object(sv,'polish',side_effect=replacement), mock.patch.object(sv,'deadline',None):
            self.assertEqual(sv._reverse_polish(f,fees,original),direct)
            self.assertIs(sv._reverse_polish(f,fees,direct),direct)

    def test_expired_budget_keeps_answer_without_reverse_polish(self):
        """Истёкший дедлайн сохраняет полный ответ и исключает обратную доводку."""
        f = np.arange(1,21).reshape(4,5)
        f[-1,-2:] = [ud.EMPTY_CELL_VALUE,19]
        fees = np.array([0,6,3,1])
        route = [[14,ud.DOWN_IVAL],[14,ud.UP_IVAL],[19,ud.LEFT_IVAL]]
        with mock.patch.multiple(sv, workers=1, interrupted=False, deadline=time.monotonic()-1), \
             mock.patch.object(sv,'_solve_general',return_value=(route,'Первый',0)), \
             mock.patch.object(sv,'_solve_candidates',return_value=[]) as search, \
             mock.patch.object(sv,'_reverse_polish') as polish:
            result = sv.solve(f,fees,force=True)
            self.assertEqual(result,route)
            self.assertEqual(search.call_count,1)
            polish.assert_not_called()

    def test_tail_deepens_after_each_depth_stops_improving(self):
        """Следующая глубина получает последний улучшенный путь, общая доводка выполняется один раз."""
        field = np.array([[1, 2, 3], [4, ud.EMPTY_CELL_VALUE, 5]])
        fees = np.array([0, 4, 2, 3])
        initial = [[2, ud.DOWN_IVAL], [2, ud.UP_IVAL]]
        shallow = []
        deep = [[5, ud.LEFT_IVAL]]
        stages = []

        def one_pass(_field, _costs, path, _until, depth):
            """Имитирует улучшения на глубинах 12 и 22 для проверки порядка вызовов."""
            if depth == 12 and path is initial:
                return shallow
            if depth == 22 and path is shallow:
                return deep
            return path

        with mock.patch.multiple(sv, _force=False, deadline=None), \
             mock.patch.object(endsearch, 'improve_tail', side_effect=one_pass) as tail, \
             mock.patch.object(sv, '_final_polish', side_effect=lambda f, c, m, stages: m) as polish:
            answer, _ = sv._refine_answer(field, fees, initial, 'Начальный путь', stages)
        self.assertIs(answer, deep)
        self.assertEqual(stages, [sv.STAGE_FREE_TAIL])
        self.assertEqual([call.args[4] for call in tail.call_args_list], [12, 12, 16, 22, 22])
        polish.assert_called_once_with(field, fees, deep, stages)

    def test_full_tail_preserves_completion_and_incumbent(self):
        """Даже при высокой цене последнего хода улучшение обязано собрать все плитки в исходных ценах."""
        field = np.array([[1, 2, 3], [4, -1, 5]])
        direct = [[5, ud.LEFT_IVAL]]
        loop = [[4, ud.RIGHT_IVAL], [4, ud.LEFT_IVAL]]
        moves = np.array(loop + direct)
        fees = (7, 11, 201, 3)
        self.assertGreater(ch.check_order(field, fees, []).target, ch.check_order(field, fees, direct).target)
        self.assertEqual(endsearch.improve_full_tail(field, fees, moves), direct)
        self.assertIs(endsearch.improve_full_tail(field, fees, direct), direct)
        self.assertIs(endsearch.improve_full_tail(field, fees, loop), loop)
        self.assertIs(endsearch.improve_full_tail(field, (0, 0, 0, 0), moves), moves)
        with mock.patch.object(ch, 'apply_order', side_effect=AssertionError('Срок уже истёк')):
            self.assertIs(endsearch.improve_full_tail(field, fees, moves, until=0), moves)
        with mock.patch.object(endsearch, 'FULL_TAIL_NODE_LIMIT', 0):
            self.assertIs(endsearch.improve_full_tail(field, fees, moves), moves)

    def test_full_tail_keeps_prefix_and_compares_both_savings(self):
        """Отступ 48 может дополнительно улучшить ответ от отступа 32, сохранив исходный префикс."""
        field = np.array([[1, 2, 3], [4, -1, 5]])
        loop = [[4, ud.RIGHT_IVAL], [4, ud.LEFT_IVAL]]
        moves = loop * 26 + [[5, ud.LEFT_IVAL]]
        fees = (0, 0, 2**62, 2**62)
        result = endsearch.improve_full_tail(field, fees, moves)
        self.assertEqual(result, moves[:5] + [[4, ud.LEFT_IVAL], [5, ud.LEFT_IVAL]])
        checked = ch.check_order(field, fees, result)
        self.assertEqual((checked.placed, checked.cost), (5, 7 * 2**62))

    def test_full_tail_can_improve_cost_at_the_same_length(self):
        """Два полных решения в девять ходов различаются ценами движений по осям."""
        field = np.array([[1, -1, 2], [8, 5, 3], [4, 7, 6]])
        fees = (7, 2, 5, 1)
        moves = [[tile, ud.strdir2int[d]] for tile, d in zip((5, 8, 4, 7, 8, 5, 2, 3, 6), 'URULDDLUU')]
        self.assertEqual(ch.check_order(field, fees, moves).cost, 43)
        answer = endsearch.improve_full_tail(field, fees, moves)
        checked = ch.check_order(field, fees, answer)
        self.assertEqual((len(answer), checked.placed, checked.cost), (9, 8, 40))

    def test_full_tail_keeps_saving_when_budget_expires_between_starts(self):
        """Первая точка получает половину времени и сохраняет улучшение, если срок второй уже истёк."""
        field = np.array([[1, 2, 3], [4, -1, 5]])
        moves = [[4, ud.RIGHT_IVAL], [4, ud.LEFT_IVAL]] * 26 + [[5, ud.LEFT_IVAL]]
        fees = (1, 1, 1, 1)
        search = endsearch._cheaper_full_tail
        clock = mock.Mock(return_value=0.0)

        def finish_at_deadline(start, prices, ceiling, depth, until):
            """Переводит часы на общий предел сразу после возврата найденного полного окончания."""
            self.assertEqual((depth, until), (32, 0.5))
            tail = search(start, prices, ceiling, depth, until)
            clock.return_value = 1.0
            return tail

        with mock.patch.object(endsearch.time, 'monotonic', clock), \
             mock.patch.object(endsearch, '_cheaper_full_tail', side_effect=finish_at_deadline):
            answer = endsearch.improve_full_tail(field, fees, moves, until=1.0)
        self.assertEqual(answer, moves[:21] + [[4, ud.LEFT_IVAL], [5, ud.LEFT_IVAL]])

    def test_full_tail_cost_matches_bounded_single_move_search(self):
        """Обратная динамика по одиночным ходам даёт точную цену для каждого старта в восьми ходах от цели."""
        goal = (1, 2, 3, 4, 5, -1)
        for costs in ((0, 0, 11, 3), (9, 0, 1, 7), (2**62,) * 4):
            optimal = {goal: 0}
            for _ in range(8):
                following = optimal.copy()
                for state, price in optimal.items():
                    blank = state.index(-1)
                    y, x = divmod(blank, 3)
                    for (dy, dx), fee in zip(((-1, 0), (1, 0), (0, -1), (0, 1)), costs):
                        if 0 <= y + dy < 2 and 0 <= x + dx < 3:
                            source = blank + 3 * dy + dx
                            previous = list(state)
                            previous[blank], previous[source] = previous[source], -1
                            key = tuple(previous)
                            following[key] = min(following.get(key, float('inf')), price + fee)
                optimal = following
            for state, expected in optimal.items():
                with self.subTest(costs=costs, start=state):
                    field = np.array(state).reshape(2, 3)
                    tail = endsearch._cheaper_full_tail(field, costs, expected + 1, 8, float('inf'))
                    self.assertIsNotNone(tail)
                    checked = ch.check_order(field, costs, tail)
                    self.assertEqual((checked.placed, checked.cost), (5, expected))
                    self.assertLessEqual(len(tail), 8)

    def test_inner_window_uses_arbitrary_goal_and_original_tile_numbers(self):
        """Цель окна содержит плитку в последней клетке, а пустая клетка находится в верхнем ряду."""
        field = np.array([[3, 5, 4], [1, 2, -1]])
        target = np.array([[3, -1, 4], [1, 5, 2]])
        fees = (0, 7, 0, 5)
        answer = endsearch._cheaper_window(field, target, fees, 13, 2, float('inf'))
        self.assertEqual(answer, [[2, ud.RIGHT_IVAL], [5, ud.DOWN_IVAL]])
        checked = ch.check_order(field, fees, answer)
        np.testing.assert_array_equal(checked.final_field, target)
        self.assertEqual(checked.cost, 12)
        self.assertIsNone(endsearch._cheaper_window(field, target, fees, 12, 2, float('inf')))
        # Бюджеты независимы, хотя окно и окончание используют одно поисковое ядро.
        with mock.patch.object(endsearch, 'FULL_TAIL_NODE_LIMIT', 0):
            self.assertEqual(endsearch._cheaper_window(field, target, fees, 13, 2, float('inf')), answer)
        with mock.patch.object(endsearch, 'INNER_WINDOW_NODE_LIMIT', 0):
            self.assertIsNone(endsearch._cheaper_window(field, target, fees, 13, 2, float('inf')))

    def test_inner_windows_cover_blocks_and_end_of_each_grid(self):
        """Отбор ограничен доступным префиксом, учитывает последнюю неполную ячейку сетки и встречные ходы."""
        loop = [[4, ud.RIGHT_IVAL], [4, ud.LEFT_IVAL]]
        eligible = 1201
        moves = (loop * 625)[:-1]
        expected = {(eligible * i // 8, 48) for i in range(8)}
        for length in (32, 48):
            starts = [s for s in range(0, eligible - length + 1, length) if s >= eligible - 512]
            expected.update((s, length) for s in [*starts, eligible - length])
        self.assertEqual(endsearch._inner_windows(moves, (0, 0, 1, 0), float('inf')), sorted(expected))
        different_tiles = [[1, ud.UP_IVAL], [2, ud.DOWN_IVAL]] + loop
        self.assertEqual(endsearch._window_saving_bound(different_tiles, 10, 3), 3)

    def test_axis_window_preserves_endpoints_and_directional_price(self):
        """В обеих ориентациях собирает промежуточное поле с произвольной пустотой и точной ценой больше int64."""
        field = np.array([[1, 2, 3], [4, -1, 5]])
        target, _ = ch.apply_order(field, [[5, ud.LEFT_IVAL], [3, ud.DOWN_IVAL]])
        price = 2**65
        for start, end, costs in ((field, target, (0, 0, price, 3)), (field.T, target.T, (price, 3, 0, 0))):
            with self.subTest(costs=costs):
                path, saving = axispath.cheaper_path(start, end, costs, price + 1, float('inf'))
                actual, counts = ch.apply_order(start, path)
                np.testing.assert_array_equal(actual, end)
                self.assertEqual((saving, ch.move_cost(costs, counts)), (1, price))
                self.assertIsNone(axispath.cheaper_path(start, end, costs, price, float('inf')))
                self.assertIsNone(axispath.cheaper_path(start, end, costs, price + 1, 0))

    def test_axis_pass_after_ordinary_windows_keeps_suffix(self):
        """После первой замены окна выбираются заново. Сдвинутый проход пересборки и близкие цены ось пропускают."""
        field = np.array([[1, 2, 3], [4, 5, -1]])
        loop = [[5, ud.RIGHT_IVAL], [5, ud.LEFT_IVAL]]
        moves = np.array(loop * 100)
        costs = (0, 0, 11, 3)
        with mock.patch.object(endsearch, '_cheaper_window', return_value=None), \
                mock.patch.object(axispath, 'cheaper_path', wraps=axispath.cheaper_path) as search:
            for prices, offset in (((1, 1, 1, 1), None), ((1, 1, 1, 2), None), (costs, 0)):
                self.assertIs(endsearch.improve_inner_windows(field, prices, moves, shifted_offset=offset), moves)
            search.assert_not_called()
        with mock.patch.object(endsearch, '_cheaper_window', side_effect=chain([[]], repeat(None))):
            result = endsearch.improve_inner_windows(field, costs, moves)
        self.assertGreater(len(moves) - len(result), max(endsearch.INNER_WINDOW_LENGTHS))
        np.testing.assert_array_equal(result[-48:], moves[-48:])
        checked = ch.check_order(field, costs, result)
        self.assertEqual(checked.placed, field.size - 1)
        self.assertLess(checked.cost, ch.check_order(field, costs, moves).cost)

    def test_axis_root_can_finish_on_free_line_at_state_limit(self):
        """Одна метка позволяет довести пустоту вдоль бесплатной линии, но не добавить поперечный ход."""
        field = np.array([[1, 2, 3], [-1, 4, 5]])
        costs = (7, 11, 0, 0)
        direct = [[4, ud.LEFT_IVAL], [5, ud.LEFT_IVAL]]
        along, _ = ch.apply_order(field, direct)
        across, _ = ch.apply_order(along, [[3, ud.DOWN_IVAL]])
        with mock.patch.object(axispath, 'STATE_LIMIT', 1):
            self.assertEqual(axispath.cheaper_path(field, along, costs, 1, float('inf')), (direct, 1))
            self.assertIsNone(axispath.cheaper_path(field, across, costs, 12, float('inf')))

    def test_inner_replacements_preserve_suffix_and_exact_large_saving(self):
        """Два соседних окна вместе дают больший выигрыш, финальные 48 ходов приводят к полной сборке."""
        field = np.array([[1, -1, 3], [4, 2, 5]])
        fees = (0, 3, 2**62, 2**62)
        loop = [[1, ud.RIGHT_IVAL], [1, ud.LEFT_IVAL]]
        suffix = loop * 23 + [[2, ud.UP_IVAL], [5, ud.LEFT_IVAL]]
        moves = np.array(loop * 32 + suffix)
        original = ch.check_order(field, fees, moves)
        answer = endsearch.improve_inner_windows(field, fees, moves)
        np.testing.assert_array_equal(answer, suffix)
        checked = ch.check_order(field, fees, answer)
        self.assertEqual((checked.placed, checked.target - original.target), (5, 32 * 2**63))
        for case, prices in ((moves, (1, 0, 0, 0)), (moves[:79], fees)):
            self.assertIs(endsearch.improve_inner_windows(field, prices, case), case)
        self.assertEqual(len(endsearch.improve_inner_windows(field, fees, moves[:80])), 48)
        self.assertIs(endsearch.improve_inner_windows(field, fees, moves, until=0), moves)

    def test_inner_windows_keep_completed_saving_on_timeout(self):
        """Первая замена сохраняется при исчерпании всего остатка времени перед вторым окном."""
        field = np.array([[1, 2, 3], [4, -1, 5]])
        moves = [[4, ud.RIGHT_IVAL], [4, ud.LEFT_IVAL]] * 56
        clock = mock.Mock(return_value=0.0)

        def finish_at_deadline(start, target, costs, ceiling, depth, until):
            """Возвращает пустой путь между совпавшими полями и переводит часы на общий предел."""
            np.testing.assert_array_equal(start, target)
            self.assertEqual((ceiling, depth, until), (32, 32, 0.25))
            clock.return_value = 1.0
            return []

        with mock.patch.object(endsearch.time, 'monotonic', clock), \
             mock.patch.object(endsearch, '_cheaper_window', side_effect=finish_at_deadline) as search:
            answer = endsearch.improve_inner_windows(field, (1, 1, 1, 1), moves, until=1.0)
        search.assert_called_once()
        self.assertEqual(answer, moves[32:])

    def test_shifted_windows_align_to_the_entire_order(self):
        """Окна хвоста начинаются на половине шага всей сетки и сохраняют последние 48 ходов."""
        moves = [[4, ud.RIGHT_IVAL], [4, ud.LEFT_IVAL]] * 630
        end = len(moves) - 48
        for offset in (0, 611):
            expected = {(s, length) for length in (32, 48) for s in range(end-512, end-length+1)
                        if (s+offset) % length == length//2 or s == end-length}
            self.assertEqual(endsearch._inner_windows(moves, (0, 0, 0, 3), float('inf'), offset), sorted(expected))

    def test_expanded_box_finds_shortcut_and_preserves_every_tile(self):
        """Кратчайший путь в нижних двух рядах требует 15 ходов, с третьим рядом достаточно 13."""
        field = np.arange(1, 10).reshape(3, 3)
        field[-1, -1] = ud.EMPTY_CELL_VALUE
        tiles = (6, 5, 8, 7, 4, 8, 5, 6, 7, 5, 8, 4, 5, 7, 6)
        moves = [[t, ud.strdir2int[d]] for t, d in zip(tiles, 'DRURDLLURDRULLD', strict=True)]
        for fee in (1, 2**61):
            costs = (fee,) * 4
            old = ch.check_order(field, costs, moves)
            paths = []
            for fast in (False, True):
                with self.subTest(fast=fast, fee=fee), mock.patch.object(sv, 'FAST_POLISH', fast):
                    args = (field, costs, moves, sv.DEEP_POLISH_SHAPES, 50_000, 40)
                    self.assertEqual(sv.polish(*args), moves)
                    paths.append(sv.polish(*args, expand=True))
                    new = ch.check_order(field, costs, paths[-1])
                    self.assertEqual((len(paths[-1]), new.cost), (13, 13 * fee))
                    np.testing.assert_array_equal(new.final_field, old.final_field)
            self.assertEqual(paths[0], paths[1])

    def test_rebuild_restores_prefix_and_scores_both_modes(self):
        """Полный режим восстанавливает начало из конца, обычный может закончить до дорогого последнего хода."""
        field = np.array([[1, 2, 3], [4, -1, 5]])
        loop = [[4, ud.RIGHT_IVAL], [4, ud.LEFT_IVAL]]
        direct = [[5, ud.LEFT_IVAL]]
        moves = loop * 5 + direct
        costs = (0, 1, 300, 2)
        for force, expected in ((True, moves[:6] + direct), (False, moves[:6])):
            with self.subTest(force=force), mock.patch.multiple(sv, _force=force, REBUILD_SUFFIX_MOVES=5):
                result = sv._rebuild_answer(field, costs, moves)
                self.assertEqual(result, expected)
                self.assertGreater(ch.check_order(field, costs, result).target, ch.check_order(field, costs, moves).target)
        with mock.patch.object(sv, '_force', True):
            self.assertIs(sv._rebuild_answer(field, (0, 0, 0, 0), moves), moves)
        with mock.patch.object(sv, 'polish', return_value=[]), self.assertRaisesRegex(ValueError, 'поле'):
            sv._rebuild_answer(field, costs, moves)

    def test_rebuild_shares_deadline_and_keeps_already_found_path(self):
        """Прямоугольникам и сдвинутым окнам передаётся один и тот же срок, найденный выигрыш сохраняется."""
        field = np.array([[1, 2, 3], [4, -1, 5]])
        loop = [[4, ud.RIGHT_IVAL], [4, ud.LEFT_IVAL]]
        moves = loop * 60 + [[5, ud.LEFT_IVAL]]
        costs = (1, 1, 1, 1)
        clock = mock.Mock(return_value=100.0)
        for external, stop in ((None, 115.0), (104.0, 104.0)):
            for expired in (False, True):
                clock.return_value = 100.0
                def pad(start, fees, tail, *args, expand, until):
                    """Убирает одну петлю и при необходимости исчерпывает бюджет первого прохода."""
                    self.assertTrue(expand)
                    self.assertEqual(until, stop)
                    clock.return_value = stop if expired else stop - 0.1
                    return tail[2:]
                with self.subTest(external=external, expired=expired), mock.patch.object(sv, '_force', True), \
                     mock.patch.object(sv.time, 'monotonic', clock), mock.patch.object(sv, 'polish', side_effect=pad), \
                     mock.patch.object(endsearch, 'improve_inner_windows', side_effect=lambda f,c,m,u,**k:m) as shifted:
                    answer = sv._rebuild_answer(field, costs, moves, external)
                    self.assertEqual(answer, moves[2:])
                    if expired:
                        shifted.assert_not_called()
                    else:
                        self.assertEqual(shifted.call_args.args[-1], stop)
                        self.assertEqual(shifted.call_args.kwargs, {'shifted_offset': 0})
        self.assertIs(sv._rebuild_answer(field, costs, moves, until=0), moves)

    def test_solve_rebuilds_after_completion_and_skips_nested_solutions(self):
        """Доводка получает уже достроенный ответ и выполняется только для внешнего вызова."""
        field = np.arange(1, 21).reshape(4, 5)
        field[-1, -2:] = [-1, 19]
        loop = [[14, ud.DOWN_IVAL], [14, ud.UP_IVAL]] * 2
        direct = [[19, ud.LEFT_IVAL]]
        fees = np.array([2, 3, 7, 5])
        with mock.patch.multiple(sv, deadline=None, answer_method='Начальная сборка'), \
             mock.patch.object(sv, '_solve', return_value=loop), mock.patch.object(sv, 'construct', return_value=direct), \
             mock.patch.object(endsearch, 'improve_full_tail', side_effect=lambda f,c,m,u:m) as tail, \
             mock.patch.object(endsearch, 'improve_inner_windows', wraps=endsearch.improve_inner_windows) as inner, \
             mock.patch.object(endsearch, 'improve_closed_loops', side_effect=lambda f,c,m,u:m) as swap, \
             mock.patch.object(sv, '_rebuild_answer', wraps=sv._rebuild_answer) as rebuild:
            self.assertEqual(sv.solve(field, fees, rounds=False, force=True), loop + direct)
            tail.assert_not_called()
            inner.assert_not_called()
            swap.assert_not_called()
            rebuild.assert_not_called()
            self.assertEqual(sv.solve(field, fees, force=True), direct)
            tail.assert_called_once_with(field, fees, loop + direct, None)
            inner.assert_called_once_with(field, fees, loop + direct, None)
            swap.assert_called_once_with(field, fees, loop + direct, None)
            self.assertEqual(rebuild.call_args.args[2], loop + direct)
            self.assertEqual(sv.answer_method, 'Начальная сборка')
            self.assertEqual(sv.answer_improvements, (sv.STAGE_REBUILD,))
        with mock.patch.object(sv, '_solve', return_value=[]), mock.patch.object(sv, 'construct', return_value=direct):
            self.assertEqual(sv.solve(field, fees, force=True), direct)
            self.assertEqual((sv.answer_method, sv.answer_improvements), ('Сборка по линиям', ()))

    def test_normal_polishes_only_complete_column_order_result(self):
        """Обе стадии получают полный путь после доводки, даже если исходный план предполагал частичную сборку."""
        field = np.arange(1, 21).reshape(4, 5)
        field[-2, -2] = ud.EMPTY_CELL_VALUE
        field[-1, -2:] = [14, 19]
        partial = [[14, ud.UP_IVAL]]
        direct = partial + [[19, ud.LEFT_IVAL]]
        loop = [[9, ud.DOWN_IVAL], [9, ud.UP_IVAL]]
        for plan_full, initial, ending, fees in (
                (False, partial, loop * 4 + direct, (1, 1, 1, 1)),
                (True, direct, partial, (1, 1, 150, 1))):
            with self.subTest(plan_full=plan_full), mock.patch.multiple(sv, workers=1, deadline=None), \
                 mock.patch.object(sv, '_plan_modes', return_value=(plan_full, False, False, False, False)), \
                 mock.patch.object(sv, '_solve_general', return_value=(initial, 'Начальная сборка', 0)), \
                 mock.patch.object(sv, '_solve_candidates', return_value=[]), \
                 mock.patch.object(sv, '_final_polish', side_effect=lambda f,c,m,stages:m), \
                 mock.patch.object(sv, '_free_tail', side_effect=lambda f,c,m,u:m), \
                 mock.patch.object(sv.columnorder, 'improve_tail', return_value=ending) as column, \
                 mock.patch.object(endsearch, 'improve_full_tail', wraps=endsearch.improve_full_tail) as tail, \
                 mock.patch.object(endsearch, 'improve_inner_windows', wraps=endsearch.improve_inner_windows) as inner:
                result = sv.solve(field, fees)
                self.assertEqual(column.call_args.args[2], initial)
                self.assertGreater(ch.check_order(field, fees, ending).target, ch.check_order(field, fees, initial).target)
                if ch.check_order(field, fees, ending).placed < field.size - 1:
                    tail.assert_not_called()
                    inner.assert_not_called()
                    self.assertEqual(result, partial)
                    self.assertEqual(sv.answer_improvements, (sv.STAGE_COLUMN_ORDER,))
                else:
                    tail.assert_called_once_with(field, fees, ending, None)
                    inner.assert_called_once_with(field, fees, direct, None)
                    self.assertEqual(result, direct)
                    checked = ch.check_order(field, fees, result)
                    self.assertEqual((checked.placed, checked.cost), (19, 2))
                    self.assertGreater(checked.target, ch.check_order(field, fees, ending).target)
                    self.assertEqual(sv.answer_improvements, (sv.STAGE_COLUMN_ORDER, sv.STAGE_FULL_TAIL))

    def test_full_answer_polish_stops_at_shared_deadline(self):
        """До срока сохраняется удешевление хвоста, а после срока следующий поиск уже не запускается."""
        field = np.array([[1, 2, 3], [4, -1, 5]])
        fees = (1, 1, 1, 1)
        direct = [[5, ud.LEFT_IVAL]]
        moves = [[4, ud.RIGHT_IVAL], [4, ud.LEFT_IVAL]] + direct
        stages = []
        clock = mock.Mock(return_value=0.0)

        def finish(board, prices, path, until):
            """Имитирует возврат выигравшего пути ровно в переданный срок."""
            clock.return_value = until
            return direct

        with mock.patch.object(sv.time, 'monotonic', clock), \
             mock.patch.object(endsearch, 'improve_full_tail', side_effect=finish) as tail, \
             mock.patch.object(endsearch, 'improve_inner_windows') as inner:
            self.assertEqual(sv._polish_full_answer(field, fees, moves, 1.0, stages), direct)
            self.assertIs(sv._polish_full_answer(field, fees, moves, 1.0, stages), moves)
            tail.assert_called_once_with(field, fees, moves, 1.0)
            inner.assert_not_called()
            self.assertEqual(stages, [sv.STAGE_FULL_TAIL])

    def test_answer_lists_only_strict_gains_of_the_winning_path(self):
        """Общая доводка отличает укорочение с той же F от прибавки и не наследует этапы другого поля."""
        field = np.arange(1, 21).reshape(4, 5)
        field[-1, -2:] = [ud.EMPTY_CELL_VALUE, 19]
        direct = [[19, ud.LEFT_IVAL]]
        loop = [[14, ud.DOWN_IVAL], [14, ud.UP_IVAL]]
        initial = loop * 3 + direct
        fees = np.array([2, 3, 7, 5])
        # Сначала выигрывает прямая доводка, затем поиск по порядку фишек и заключительная пересборка.
        def first_pass(board, prices, path, *args):
            """Заменяет только исходный путь. Следующий круг получает уже укороченный вариант."""
            return path[2:] if len(path) == len(initial) else path
        with mock.patch.multiple(sv, workers=1, deadline=None), \
             mock.patch.object(sv, '_solve_general', return_value=(initial, 'Начальная сборка', 0)), \
             mock.patch.object(sv, '_solve_candidates', return_value=[]), mock.patch.object(sv, 'polish', first_pass), \
             mock.patch.object(sv, '_reverse_polish', side_effect=lambda f,c,m:m), \
             mock.patch.object(sv.columnorder, 'improve_tail', side_effect=lambda f,c,m,*args:m[2:]), \
             mock.patch.object(endsearch, 'improve_full_tail', side_effect=lambda f,c,m,*args:m), \
             mock.patch.object(endsearch, 'improve_inner_windows', side_effect=lambda f,c,m,*args:m), \
             mock.patch.object(endsearch, 'improve_closed_loops', side_effect=lambda f,c,m,*args:m), \
             mock.patch.object(sv, '_rebuild_answer', side_effect=lambda f,c,m,u:m[2:]):
            self.assertEqual(sv.solve(field, fees, force=True), direct)
            self.assertEqual(sv.answer_method, 'Начальная сборка')
            self.assertEqual(sv.answer_improvements, (sv.STAGE_DIRECT, sv.STAGE_COLUMN_ORDER, sv.STAGE_REBUILD))
        solved = np.array([[1, 2], [3, ud.EMPTY_CELL_VALUE]])
        self.assertEqual(sv.solve(solved, fees, force=True), [])
        self.assertEqual((sv.answer_method, sv.answer_improvements), ('Поле уже собрано', ()))

        stages = []
        tied = direct + [[19, ud.RIGHT_IVAL]] + direct
        self.assertEqual(sv._final_polish(field, (0, 0, 0, 0), tied, stages), direct)
        self.assertEqual(stages, [])
        for _ in range(2):
            self.assertEqual(sv._final_polish(field, fees, tied, stages), direct)
        self.assertEqual(stages, [sv.STAGE_DIRECT])

    def test_first_moves_from_an_ending_have_their_own_method(self):
        """При пустом начальном пути источником становится поиск, действительно построивший первые ходы."""
        field = np.arange(1, 21).reshape(4, 5)
        field[-1, -2:] = [ud.EMPTY_CELL_VALUE, 19]
        direct = [[19, ud.LEFT_IVAL]]
        for free, title in ((True, sv.STAGE_FREE_TAIL), (False, sv.STAGE_COLUMN_ORDER)):
            with self.subTest(free=free), mock.patch.multiple(sv, workers=1, deadline=None), \
                 mock.patch.object(sv, '_solve_general', return_value=([], 'Начальная сборка', 0)), \
                 mock.patch.object(sv, '_solve_candidates', return_value=[]), \
                 mock.patch.object(sv, '_free_tail', side_effect=lambda f,c,m,u:direct if free else m), \
                 mock.patch.object(sv.columnorder, 'improve_tail', side_effect=lambda f,c,m,*args:m if free else direct):
                self.assertEqual(sv.solve(field, np.ones(4, dtype=int)), direct)
                self.assertEqual((sv.answer_method, sv.answer_improvements), (title, (title,)))

    def test_deep_tail_checks_time_inside_the_subtree(self):
        """Истечение срока внутри глубокого поиска на Python сохраняет уже достигнутое улучшение."""
        field = np.array([[1, 2, 3], [ud.EMPTY_CELL_VALUE, 4, 5]])
        clock = mock.Mock(side_effect=(0.0, 0.0, 2.0))
        # Тот же срок у перебора на Numba проверяет test_fastwindow
        with mock.patch.object(endsearch, 'fastwindow', None), mock.patch.object(endsearch.time, 'monotonic', clock):
            moves = endsearch.improve_tail(field, [0, 0, 0, 0], [], until=1.0, depth=22)
        self.assertEqual(clock.call_count, 3)
        self.assertEqual(ch.check_order(field, [0, 0, 0, 0], moves).target, ud.TILE_REWARD * (field.size - 1))

    def test_tail_matches_exhaustive_neighbourhood_and_respects_time(self):
        """Независимый перебор по полным состояниям с теми же точками старта учитывает бесплатные ходы и чётность."""
        fees = np.array([0, 11, 5, 2])
        route = [[4,ud.LEFT_IVAL], [5,ud.LEFT_IVAL]]
        for top in ([2,3,1], [3,2,1]):
            f = np.array([top,[ud.EMPTY_CELL_VALUE,4,5]])
            best = ch.check_order(f,fees,route).target
            for cut in {max(0,len(route)-k) for k in endsearch.TAIL_REWINDS}:
                r = ch.check_order(f,fees,route[:cut])
                wave = {tuple(r.final_field.flat):r.cost}
                for _ in range(endsearch.TAIL_DEPTH+1):
                    following = {}
                    for state,paid in wave.items():
                        z = state.index(ud.EMPTY_CELL_VALUE)
                        y,x = divmod(z,f.shape[1])
                        best = max(best,ud.TILE_REWARD*sum(t==i+1 for i,t in enumerate(state))-paid)
                        for d,(dy,dx) in ud.intdir2blank_offset.items():
                            if 0<=y-dy<f.shape[0] and 0<=x-dx<f.shape[1]:
                                q = z-dy*f.shape[1]-dx
                                t = list(state)
                                t[z],t[q] = t[q],t[z]
                                key = tuple(t)
                                following[key] = min(following.get(key,float('inf')),paid+int(fees[ud.intdir2costidx[d]]))
                    wave = following
            with self.subTest(top=top):
                answer = endsearch.improve_tail(f,fees,route)
                self.assertGreater(best,ch.check_order(f,fees,route).target)
                self.assertEqual(ch.check_order(f,fees,answer).target,best)
                self.assertIs(endsearch.improve_tail(f,fees,route,time.monotonic()-1),route)
