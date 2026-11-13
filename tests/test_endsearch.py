"""Проверки выровненных цен, обратной доводки и свободного окончания пути."""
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
    def test_balanced_prices_keep_axis_sums_and_exact_cost(self):
        """Поправка к стоимости полного пути определяется только начальной и конечной пустыми клетками."""
        costs = np.array([1, 8, 12, 0])
        other = sv._balanced_prices(costs)
        self.assertEqual(other.tolist(), [4, 5, 6, 6])
        self.assertIsNone(sv._balanced_prices([2, 3, 4, 4]))
        hi = 2**63-1
        self.assertEqual(sv._balanced_prices([hi-4, hi, 2, 2]).tolist(), [hi-2, hi-2, 2, 2])
        f = np.array([[1, 2, 3], [4, ud.EMPTY_CELL_VALUE, 5]])
        direct = [[5, ud.LEFT_IVAL]]
        loop = [[2, ud.DOWN_IVAL], [2, ud.UP_IVAL]]
        for path in (direct, loop+direct, loop+loop+direct):
            self.assertEqual(sv._complete_cost(f, other, path)-sv._complete_cost(f, costs, path), -6)
        self.assertEqual(sv._complete_cost(f, [2**62, 2**62, 3, 5], loop*2+direct), 2**64+3)
        self.assertEqual(sv._complete_cost(f, costs, []), float('inf'))

    def test_balanced_repeat_reuses_selected_worker_parameters(self):
        """Второй план различает самый широкий штатный луч, адаптивный CPU и широкий первый поиск GPU."""
        scale, spread = max(sv.ROUNDS_SPREAD_RUNS)
        original = (scale, sv.ROUNDS_CELLS, sv.ROUNDS_SWEEPS, True, spread)
        self.assertTrue(sv._balanced_beam('begin', ('beam', {'far': 0.1})))
        self.assertFalse(sv._balanced_beam('begin', ('beam', {})))
        self.assertFalse(sv._balanced_beam('middle', sv.MIDDLE_CELLS))
        self.assertTrue(sv._balanced_beam('rounds', original))
        self.assertTrue(sv._balanced_beam('rounds', (*original, sv.ROUNDS_AUTO)))
        self.assertTrue(sv._balanced_beam('rounds', (*original, 2, True)))
        self.assertFalse(sv._balanced_beam('rounds', (*original, 2)))

        f = np.arange(1, 48*48+1).reshape(48,48)
        f[-1,-1] = ud.EMPTY_CELL_VALUE
        fees = np.array([0, 5, 8, 2])
        selected, pool = [], object()
        with mock.patch.multiple(sv, _force=True, all_methods=False, interrupted=False, deadline=time.monotonic()+1800), \
             mock.patch.object(sv, 'nearly_solved', return_value=False), \
             mock.patch.object(sv, 'gpu_ready', return_value=True), \
             mock.patch.object(sv, '_run_candidate_plan', return_value=[]) as run:
            sv._solve_candidates(f,fees,True,True,pool,spread=True,auto=True,repeat_plan=selected)
            planned, gpu_pair = run.call_args.args[2], run.call_args.args[5]
            self.assertIsNotNone(gpu_pair)
            self.assertEqual([t for t in selected if t[1]=='rounds' and t[2][-1] is True], [planned[gpu_pair[0]]])
            self.assertTrue(all(any(t is p for p in planned) for t in selected))
            with mock.patch.object(sv, 'deadline', time.monotonic()+300):
                sv._refine_answer(f,fees,[],'Первый',sv._balanced_prices(fees),selected,pool)
            self.assertIs(run.call_args.args[2],selected)

    def test_fixed_cpu_first_is_repeated_when_no_adaptive_worker_exists(self):
        """На большой доске остаётся штатный CPU с наиболее широким первым лучом рядом с GPU."""
        f = np.arange(1, 10001).reshape(100,100)
        f[-1,-1] = ud.EMPTY_CELL_VALUE
        with mock.patch.multiple(sv, _force=True, all_methods=False, deadline=time.monotonic()+1800), \
             mock.patch.object(sv, 'nearly_solved', return_value=False), \
             mock.patch.object(sv, 'gpu_ready', return_value=True), \
             mock.patch.object(sv, '_run_candidate_plan', return_value=[]) as run:
            selected = []
            sv._solve_candidates(f,np.array([3,9,1,6]),True,True,object(),spread=True,first=True,repeat_plan=selected)
            ordinary = [t for t in run.call_args.args[2] if t[1]=='rounds' and len(t[2])==6]
            fixed = max(ordinary,key=lambda t:t[2][5])
            self.assertEqual([t for t in selected if t in ordinary], [fixed])
            self.assertTrue(any(t is fixed for t in selected))

    def test_forced_repeat_compares_finished_paths_at_original_prices(self):
        """Неполный или более дорогой второй ответ сохраняет первый; дешёвый полный его заменяет."""
        f = np.arange(1, 21).reshape(4, 5)
        f[-1, -2:] = [ud.EMPTY_CELL_VALUE, 19]
        costs = np.array([0, 6, 3, 1])
        direct = [[19, ud.LEFT_IVAL]]
        loop = [[14, ud.DOWN_IVAL], [14, ud.UP_IVAL]]
        old = loop+direct
        task = ('Второй', 'begin', ('beam', {'far': 0.1}))
        for alternative, expected in (([],old),(loop+old,old),(direct,direct)):
            def original_plan(field, fees, *args, repeat_plan):
                np.testing.assert_array_equal(fees, costs)
                repeat_plan.append(task)
                return []
            def repeat(field, fees, plan, pool):
                self.assertEqual(fees.tolist(), [3, 3, 2, 2])
                self.assertIs(plan[0], task)
                return [(alternative,'Второй')]
            with self.subTest(path=alternative), mock.patch.multiple(sv, workers=1, interrupted=False, deadline=None), \
                 mock.patch.object(sv, '_solve_general', return_value=(old,'Первый',0)), \
                 mock.patch.object(sv, '_solve_candidates', side_effect=original_plan), \
                 mock.patch.object(sv, '_run_candidate_plan', side_effect=repeat), \
                 mock.patch.object(sv, '_final_polish', side_effect=lambda f,c,m:m), \
                 mock.patch.object(sv, '_reverse_polish', side_effect=lambda f,c,m:m):
                result = sv.solve(f, costs, force=True)
                self.assertEqual(sv._complete_cost(f,costs,result), sv._complete_cost(f,costs,expected))

    def test_overlap_keeps_delivered_answer_when_original_times_out(self):
        """При истечении срока достоверный полный путь повтора участвует в выборе по исходным ценам."""
        field = np.arange(1, 21).reshape(4, 5)
        field[-1, -2:] = [ud.EMPTY_CELL_VALUE, 19]
        fees = np.array([0, 6, 3, 1])
        direct = [[19, ud.LEFT_IVAL]]
        initial = [[14, ud.DOWN_IVAL], [14, ud.UP_IVAL]] + direct

        def search(board, prices, *args, repeat_plan, repeat, on_primary_done):
            """Возвращает уже полученный ответ повтора перед остановкой последней исходной задачи."""
            repeat_prices, selected, winners = repeat
            np.testing.assert_array_equal(repeat_prices, sv._balanced_prices(fees))
            self.assertIs(selected, repeat_plan)
            winners.append((direct, 'Второй'))
            sv.deadline = time.monotonic() - 1
            sv.interrupted = True
            return []

        with mock.patch.multiple(sv, workers=2, deadline=time.monotonic()+1800, interrupted=False), \
                mock.patch.object(sv, '_pool'), mock.patch.object(sv, '_solve_candidates', side_effect=search), \
                mock.patch.object(sv, '_solve_general', return_value=(initial, 'Первый', 0)), \
                mock.patch.object(sv, '_run_candidate_plan', side_effect=AssertionError('Повтор запущен дважды')):
            result = sv.solve(field, fees, force=True)
            self.assertEqual(result, direct)
            self.assertEqual(sv.answer_method, 'Второй (выровненные цены)')

    def test_primary_polish_error_stops_running_repeat_without_retry(self):
        """Ошибка доводки в родителе прерывает работающий повтор и доходит до вызывающего solve."""
        field = np.arange(1, 21).reshape(4, 5)
        field[-1, -2:] = [ud.EMPTY_CELL_VALUE, 19]
        fees = np.array([0, 6, 3, 1])
        direct = [[19, ud.LEFT_IVAL]]
        initial = [[14, ud.DOWN_IVAL], [14, ud.UP_IVAL]] + direct
        plan = [('Первый', 'begin', ('beam', {}))]

        def search(field, prices, full, rounds, pool, *args, repeat_plan, repeat, on_primary_done):
            """Оставляет по одной задаче в каждом плане, используя настоящий планировщик и обработку победителя."""
            repeat_plan.extend(plan)
            return sv._run_candidate_plan(field, prices, plan, pool, repeat=repeat, on_primary_done=on_primary_done)

        for error in (MemoryError(), TimeoutError(), KeyboardInterrupt()):
            ready, running = Future(), Future()
            ready.set_result(((direct, 0, [(0, sv._score(field, fees, direct))]), False))
            pool = mock.Mock()
            pool.submit.side_effect = [ready, running]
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
                stop.assert_called_once_with(pool)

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

    def test_no_repeat_when_original_used_the_budget(self):
        """Истёкший дедлайн сохраняет полный ответ и исключает обе дополнительные стадии."""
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
            answer, _ = sv._refine_answer(field, fees, initial, 'Начальный путь', None, [], None)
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
