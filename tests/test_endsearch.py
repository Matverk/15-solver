"""Проверки выровненных цен, обратной доводки и свободного окончания пути."""
import time
import unittest

import numpy as np

import checker as ch
import defines as ud
import endsearch


class EndSearchTests(unittest.TestCase):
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
