"""Проверки единственного плана, обратной доводки и свободного окончания пути."""
from concurrent.futures import Future
import time
import unittest
from unittest import mock

import numpy as np

import checker as ch
import defines as ud
import endsearch
import solver as sv


class EndSearchTests(unittest.TestCase):
    def test_forced_plan_compares_finished_paths_at_original_prices(self):
        """Неполный или более дорогой кандидат сохраняет начальный путь; дешёвый полный его заменяет."""
        f = np.arange(1, 21).reshape(4, 5)
        f[-1, -2:] = [ud.EMPTY_CELL_VALUE, 19]
        costs = np.array([0, 6, 3, 1])
        direct = [[19, ud.LEFT_IVAL]]
        loop = [[14, ud.DOWN_IVAL], [14, ud.UP_IVAL]]
        old = loop+direct
        for alternative, expected in (([],old),(loop+old,old),(direct,direct)):
            def search(field, fees, *args, search_costs, long_budget):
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
                 mock.patch.object(sv, '_final_polish', side_effect=lambda f,c,m:m), \
                 mock.patch.object(sv, '_reverse_polish', side_effect=lambda f,c,m:m), \
                 mock.patch.object(sv.columnorder, 'improve_tail', wraps=sv.columnorder.improve_tail) as ending:
                result = sv.solve(f, costs, force=True)
                # Выбор между кандидатами проверяется до доводки, которая сама убирает петлю из победителя.
                ending.assert_called_once()
                self.assertEqual(ending.call_args.args[2], expected)
                stages = [call.args for call in progress.call_args_list if call.args[0].startswith('Порядок плиток')]
                self.assertEqual(stages, [('Порядок плиток', True)])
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

        def search(board, prices, *args, search_costs, long_budget):
            """Доставляет готовый ответ единственного плана после истечения общего срока."""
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

        def search(field, prices, full, rounds, pool, *args, search_costs, long_budget):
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

        def one_pass(_field, _costs, path, _until, depth):
            """Имитирует улучшения на глубинах 12 и 22 для проверки порядка вызовов."""
            if depth == 12 and path is initial:
                return shallow
            if depth == 22 and path is shallow:
                return deep
            return path

        with mock.patch.multiple(sv, _force=False, deadline=None), \
             mock.patch.object(endsearch, 'improve_tail', side_effect=one_pass) as tail, \
             mock.patch.object(sv, '_final_polish', side_effect=lambda f, c, m: m) as polish:
            answer, _ = sv._refine_answer(field, fees, initial, 'Начальный путь')
        self.assertIs(answer, deep)
        self.assertEqual([call.args[4] for call in tail.call_args_list], [12, 12, 16, 22, 22])
        polish.assert_called_once_with(field, fees, deep)

    def test_deep_tail_checks_time_inside_the_subtree(self):
        """Истечение срока внутри глубокого поиска сохраняет уже достигнутое улучшение."""
        field = np.array([[1, 2, 3], [ud.EMPTY_CELL_VALUE, 4, 5]])
        clock = mock.Mock(side_effect=(0.0, 0.0, 2.0))
        with mock.patch.object(endsearch.time, 'monotonic', clock):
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
