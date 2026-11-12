"""Проверки выровненных цен, обратной доводки и свободного окончания пути."""
import time
import unittest
from unittest import mock

import numpy as np

import checker as ch
import defines as ud
import endsearch
import solver as sv


class EndSearchTests(unittest.TestCase):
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
