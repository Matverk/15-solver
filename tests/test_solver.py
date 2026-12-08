"""Тесты решателя. Запуск из корня репозитория: python -m unittest discover tests"""
from contextlib import redirect_stderr
import inspect
import io
import math
import multiprocessing
import os
import random
import subprocess
import sys
import time
import unittest
from unittest import mock

import numpy as np
from colorama import Fore

import checker as ch
import defines as ud
from main import writeout_result
import solver as sv
from main import ConsoleProgress

E = ud.EMPTY_CELL_VALUE
OUT_FPATH = 'testgenout.txt'


def random_field(rng, rows, cols):
    vals = list(range(1, rows*cols)) + [E]
    rng.shuffle(vals)
    return np.array(vals).reshape(rows, cols)


def pause(field, costs, seconds):
    """Задача для _run (процессы находят её по имени модуля), которая идёт seconds секунд"""
    time.sleep(seconds)
    return seconds


class GenRandomField(unittest.TestCase):
    def test_write_rand_field_to_file(self):
        """Создание 1 случайной задачи в новом файле"""
        rng = random.Random()
        rows, cols = 20, 20
        field = random_field(rng, rows, cols)
        costs = np.array([1, 1, 1, 1], dtype=int)
        order = []
        ch_res = ch.check_order(field, costs, order)
        writeout_result(OUT_FPATH, ch_res.target, ch_res.final_field, costs, order)
    
    def test_write_rand_solvable_field(self):
        """Создание 1 случайной решаемой задачи в файле"""
        rng = random.Random()
        rows, cols = 10, 10
        for i in range(10000):
            field = random_field(rng, rows, cols)
            if ch.is_solvable(field):
                break
        costs = np.array([1, 1, 1, 1], dtype=int)
        order = []
        ch_res = ch.check_order(field, costs, order)
        writeout_result(OUT_FPATH, ch_res.target, ch_res.final_field, costs, order)


class TestConstruct(unittest.TestCase):
    def test_random_boards(self):
        """Сборка без обрезки: решаемое поле собирается целиком, нерешаемое - кроме одной фишки.
        Цены до 4, поэтому последний блок (не больше 21 хода) выгодно собирать полностью."""
        rng = random.Random(1)
        for _ in range(300):
            rows, cols = rng.randint(2, 8), rng.randint(2, 8)
            field = random_field(rng, rows, cols)
            costs = np.array([rng.randint(1, 4) for _ in range(4)])
            with self.subTest(field=field.tolist(), costs=costs.tolist()):
                result = ch.check_order(field, costs, sv.construct(field, costs))
                want = rows*cols-1 if ch.is_solvable(field) else rows*cols-2
                self.assertEqual(result.placed, want)

    def test_variants(self):
        """Все варианты сборки (веса добавки, сначала столбец у квадратной области) собирают поле так же полно"""
        rng = random.Random(6)
        for _ in range(40):
            n = rng.randint(3, 7)
            rows, cols = n, n + rng.choice([0, 0, 1])
            field = random_field(rng, rows, cols)
            costs = np.array([rng.randint(1, 4) for _ in range(4)])
            want = rows*cols-1 if ch.is_solvable(field) else rows*cols-2
            for away, col_first in sv.CONSTRUCT_VARIANTS:
                with self.subTest(field=field.tolist(), costs=costs.tolist(), away=away, col_first=col_first):
                    moves = sv.construct(field, costs, away=away, col_first=col_first)
                    self.assertEqual(ch.check_order(field, costs, moves).placed, want)

    def test_narrow_boards(self):
        """Поля шириной или высотой 2: последние две фишки линии часто требуют перебора в окне"""
        rng = random.Random(2)
        for rows, cols in [(2, 12), (12, 2), (3, 10), (10, 3)] * 10:
            field = random_field(rng, rows, cols)
            result = ch.check_order(field, np.array([1, 1, 1, 1]), sv.construct(field, np.array([1, 1, 1, 1])))
            self.assertEqual(result.placed, rows*cols-1 if ch.is_solvable(field) else rows*cols-2)

    def test_cost_20x20(self):
        """Полная сборка случайного поля 20 x 20 при единичных ценах с переоптимизацией дешевле 1.8 * 20^3 ходов
        (сейчас около 1.72 * 20^3, без переоптимизации около 1.77 * 20^3; с одинаковой добавкой за любой сдвиг
        фишки от места выходило 1.84 * 20^3, без попутного сдвига фишек к их местам - около 2.4 * 20^3)"""
        rng = random.Random(6)
        costs = np.array([1, 1, 1, 1])
        total = 0
        for field in (random_field(rng, 20, 20) for _ in range(3)):
            moves = sv.construct(field, costs)
            polished = sv.polish(field, costs, moves)
            before, after = ch.check_order(field, costs, moves), ch.check_order(field, costs, polished)
            self.assertEqual(after.placed, before.placed)
            self.assertLess(after.cost, before.cost)
            total += after.cost
        self.assertLess(total / 3, 1.8 * 20**3)

    def test_give_up(self):
        """Сборка бросается на большом случайном поле, где она не окупится, и доводится до конца там, где окупается"""
        rng = random.Random(7)
        costs = np.array([1, 1, 1, 1])
        field = random_field(rng, 70, 70)
        moves = sv.construct(field, costs, give_up=True)
        self.assertLess(len(moves), 70**3 // 4)     # полная сборка - около 1.8 * 70^3 ходов
        ch.check_order(field, costs, moves)
        field = random_field(rng, 20, 20)
        result = ch.check_order(field, costs, sv.construct(field, costs, give_up=True))
        self.assertEqual(result.placed, 399 if ch.is_solvable(field) else 398)

    @unittest.skipIf(sv.fastline is None, 'нет numba')
    def test_fast_plan_same(self):
        """План фишки в машинном коде (fastline) ход в ход тот же, что у Python-версии: случайные закреплённые
        клетки (перекрытое кольцо, обходы пошире, недостижимые цели), веса away, пределы budget.
        Закреплённые клетки после плана тоже те же"""
        rng = random.Random(11)
        kinds = set()   # None, пустой и непустой план - все виды ответа
        for _ in range(60):
            rows, cols = rng.randint(2, 12), rng.randint(2, 12)
            costs = np.array([rng.choice([0, 1, 3, 7, 50]) for _ in range(4)])
            board = sv.Board(random_field(rng, rows, cols), costs)
            board.away = [rng.choice([2, 5, 10**6, 4 * 10**7]) for _ in range(board.size)]
            for _ in range(30):
                locked = bytearray(int(rng.random() < 0.3) for _ in range(board.size))
                locked[board.blank] = 0
                tile, target = rng.randrange(1, board.size), rng.randrange(board.size)
                budget = None if rng.random() < 0.6 else rng.randint(0, 40) * 10**6
                board.locked = bytearray(locked)
                fast = board._plan_tile(tile, target, budget)
                fast_locked = board.locked
                board.locked = bytearray(locked)
                with mock.patch.object(sv.Board, '_plan_tile_fast', return_value=False):
                    slow = board._plan_tile(tile, target, budget)
                with self.subTest(rows=rows, cols=cols, costs=costs.tolist(), tile=tile, target=target, budget=budget):
                    self.assertEqual(fast, slow)
                    self.assertEqual(fast_locked, board.locked)
                kinds.add(None if slow is None else bool(slow))
                if slow and rng.random() < 0.5:     # поле меняется, копия cells - вместе с ним
                    board.locked = bytearray(board.size)
                    for j in slow:
                        board.step_blank(j)
                    self.assertEqual(list(board._cell_arr), board.cells)
        self.assertEqual(kinds, {None, False, True})

    @unittest.skipIf(sv.fastline is None, 'нет numba')
    def test_fast_construct_same(self):
        """Сборка по линиям и жадная установка с планом в машинном коде дают те же ходы, что с Python-версией"""
        rng = random.Random(12)
        for _ in range(6):
            rows, cols = rng.randint(4, 24), rng.randint(4, 24)
            field = random_field(rng, rows, cols)
            while not ch.is_solvable(field):    # с -f последний блок нерешаемого поля не собрать целиком
                field = random_field(rng, rows, cols)
            costs = np.array([rng.choice([1, 2, 3, 7, 11]) for _ in range(4)])

            def greedy():
                board = sv.Board(field, costs)
                for pay_travel in (True, False):
                    board.place_cheap_tiles(pay_travel)
                return board.moves

            for force in (False, True):
                with self.subTest(field=field.tolist(), costs=costs.tolist(), force=force), \
                        mock.patch.object(sv, '_force', force):
                    fast = [sv.construct(field, costs, True, *variant) for variant in sv.CONSTRUCT_VARIANTS[:2]]
                    fast.append(greedy())
                    with mock.patch.object(sv.Board, '_plan_tile_fast', return_value=False):
                        slow = [sv.construct(field, costs, True, *variant) for variant in sv.CONSTRUCT_VARIANTS[:2]]
                        slow.append(greedy())
                    self.assertEqual(fast, slow)

    @unittest.skipIf(sv.fastline is None, 'нет numba')
    def test_fast_plan_limits(self):
        """Копии cells и away для fastline меняются вместе с ними; при огромных весах away и ценах план строит
        Python-версия (_plan_tile_fast - False)"""
        rng = random.Random(13)
        field = random_field(rng, 6, 7)
        board = sv.Board(field, np.array([1, 2, 3, 4]))
        snap = board._snapshot()
        board.move_tile(5, 20)
        self.assertEqual((list(board._cell_arr), board.pos[5]), (board.cells, 20))
        board._restore(snap)
        self.assertEqual(list(board._cell_arr), board.cells)
        self.assertEqual(board.cells, field.ravel().tolist())
        board.away[3] = 7
        board.away[-1] = 9
        self.assertEqual(list(board.away.arr), board.away)
        board.away[1:3] = [5, 6]
        self.assertEqual(list(board.away.arr), board.away)
        kept = board.away
        board.away = kept[:]
        self.assertIsInstance(board.away, sv._Weights)
        board.away = kept
        self.assertIs(board.away, kept)
        self.assertIsNot(board._plan_tile_fast(1, 0, None), False)
        board.away[0] = 2**70
        self.assertIsNone(board.away.arr)
        self.assertIs(board._plan_tile_fast(1, 0, None), False)
        huge = sv.Board(field, np.array([10**15] * 4))
        self.assertEqual(huge._line_limit, -1)
        self.assertIs(huge._plan_tile_fast(1, 0, None), False)
        ch.check_order(field, np.array([10**15] * 4), sv.construct(field, np.array([10**15] * 4)))


class TestPolish(unittest.TestCase):
    def test_same_final_field(self):
        """Переоптимизация не меняет конечное поле и не повышает стоимость (цены с нулями и разные по направлениям)"""
        rng = random.Random(8)
        saved = 0
        for _ in range(150):
            rows, cols = rng.randint(2, 9), rng.randint(2, 9)
            field = random_field(rng, rows, cols)
            costs = np.array([rng.choice([0, 1, 2, 5, 30]) for _ in range(4)])
            moves = sv.construct(field, costs)
            with self.subTest(field=field.tolist(), costs=costs.tolist()):
                before = ch.check_order(field, costs, moves)
                after = ch.check_order(field, costs, sv.polish(field, costs, moves))
                self.assertTrue(np.array_equal(before.final_field, after.final_field))
                self.assertLessEqual(after.cost, before.cost)
                saved += before.cost - after.cost
        self.assertGreater(saved, 0)

    def test_score(self):
        """Быстрый подсчёт F (_score) совпадает с проверкой ORDER: решения сборкой, их начала и пустой ORDER
        на решаемых и нерешаемых полях, цены с нулями и разные по направлениям"""
        rng = random.Random(12)
        for _ in range(60):
            rows, cols = rng.randint(2, 9), rng.randint(2, 9)
            field = random_field(rng, rows, cols)
            costs = np.array([rng.choice([0, 1, 2, 5, 30]) for _ in range(4)])
            moves = sv.construct(field, costs)
            for order in (moves, moves[:rng.randint(0, len(moves))], []):
                with self.subTest(field=field.tolist(), costs=costs.tolist(), moves=len(order)):
                    self.assertEqual(sv._score(field, costs, order), ch.check_order(field, costs, order).target)

    def test_deep_polish(self):
        """Глубокая переоптимизация тоже не меняет конечное поле и не повышает стоимость, а на 4 x 4 заметно
        укорачивает сборку"""
        rng = random.Random(11)
        before_total = after_total = 0
        for _ in range(6):
            rows, cols = rng.choice([(4, 4), (3, 5), (3, 4)])
            field = random_field(rng, rows, cols)
            costs = np.array([rng.choice([0, 1, 1, 2, 7]) for _ in range(4)])
            moves = sv.polish(field, costs, sv.construct(field, costs))
            with self.subTest(field=field.tolist(), costs=costs.tolist()):
                before = ch.check_order(field, costs, moves)
                after = ch.check_order(field, costs, sv.deep_polish(field, costs, moves))
                self.assertTrue(np.array_equal(before.final_field, after.final_field))
                self.assertLessEqual(after.cost, before.cost)
                before_total += before.cost
                after_total += after.cost
        self.assertLess(after_total, 0.9 * before_total)

    def test_final_polish(self):
        """Доводка ответа (_final_polish) удешевляет сборку 9 x 9 сверх deep_polish, не меняя конечного поля;
        после срока ходы - как есть, и не отмечается, что предел времени что-то оборвал"""
        rng = random.Random(3)
        field, costs = random_field(rng, 9, 9), np.array([1, 2, 1, 1])
        moves = sv.deep_polish(field, costs, sv.polish(field, costs, sv.construct(field, costs)))
        before = ch.check_order(field, costs, moves)
        after = ch.check_order(field, costs, sv._final_polish(field, costs, moves))
        self.assertTrue(np.array_equal(before.final_field, after.final_field))
        self.assertLess(after.cost, before.cost)
        try:
            sv.deadline = time.monotonic() - 1
            self.assertEqual(sv._final_polish(field, costs, moves), moves)
            self.assertFalse(sv.interrupted)
        finally:
            sv.deadline, sv.reserve, sv.interrupted = None, 0.0, False

    @unittest.skipIf(sv.fastpolish is None, 'нет numba')
    def test_fast_polish(self):
        """Переоптимизация в машинном коде (fastpolish) даёт те же ходы, что на Python: цены с нулями и разные по
        направлениям, обычная и глубокая (окна до 16 клеток, участки до 24-40 шагов), с конфликтами в линиях и без них,
        длинный путь (много пачек шагов), путь, который становится длиннее, чем помещается в массивы (тогда они
        растут); глубокая переоптимизация целиком (на Python - с кэшем поисков)"""
        rng = random.Random(3)
        statuses = []
        run = sv.fastpolish.run

        def counted(*args):
            statuses.append(run(*args))
            return statuses[-1]

        deep = (sv.DEEP_POLISH_SHAPES, 5000, 24)
        cases = [((rng.randint(3, 8), rng.randint(3, 8)), costs, kind) for costs in ((0, 0, 30, 30), (30, 30, 0, 0))
                 for _ in range(6) for kind in ((), deep)]
        cases += [((10, 10), (1, 4, 1, 1), (sv.DEEP_POLISH_SHAPES, 20000, 30)), ((15, 15), (1, 1, 1, 1), ()),
                  ((15, 15), (1, 1, 1, 1), deep), ((9, 6), (2, 0, 1, 5), ((((2, 2), (1, 6)), 50, None)))]
        cases += [((rng.randint(3, 6), rng.randint(3, 6)), [rng.choice([0, 1, 1, 2, 30]) for _ in range(4)], kind)
                  for _ in range(4) for kind in ((sv.DEEP_POLISH_SHAPES, 20000, 30, True),
                                                 (sv.DEEP_POLISH_SHAPES, 50000, 40, True), 'deep_polish')]
        changed = 0
        for (rows, cols), costs, kind in cases:
            field, costs = random_field(rng, rows, cols), np.array(costs)
            moves = sv.construct(field, costs)
            with self.subTest(field=field.tolist(), costs=costs.tolist(), kind=kind):
                runs = []
                for fast in (False, True):
                    sv._window_results.clear()
                    with mock.patch.object(sv, 'FAST_POLISH', fast), mock.patch.object(sv, 'FAST_POLISH_SPARE', 0.0), \
                            mock.patch.object(sv.fastpolish, 'run', counted):
                        runs.append(sv.deep_polish(field, costs, moves) if kind == 'deep_polish' else
                                    sv.polish(field, costs, moves, *kind))
                self.assertEqual(runs[1], runs[0])
                changed += runs[0] != moves
        self.assertGreater(changed, len(cases) - 3)
        self.assertIn(sv.fastpolish.GROW, statuses)
        self.assertGreater(statuses.count(sv.fastpolish.BATCH), 5)

    def test_box_path_conflicts(self):
        """Поиск в окне с конфликтами в линиях находит пути той же стоимости, что и без них (оценка
        не завышает стоимость), и найденный путь переводит расположение start в goal"""
        rng = random.Random(12)
        moved = 0
        for k in range(60):
            # окна до 9 клеток - случайные расположения, больше - недалеко от goal (иначе поиск долгий)
            h, w, steps = rng.choice([(3, 3, 300), (2, 4, 300), (4, 2, 300), (2, 3, 300)] if k % 3 else
                                     [(4, 4, 30), (3, 5, 30), (5, 3, 30), (3, 4, 40)])
            tile = [rng.choice([1, 2, 5, 30]) for _ in range(4)]    # цены фишки вниз, вверх, вправо, влево
            geom = sv._box_geometry(h, w, *tile, tile)
            goal = list(range(1, h*w)) + [E]
            rng.shuffle(goal)
            start, z = goal[:], goal.index(E)
            for _ in range(steps):  # случайный путь свободной клетки от goal
                j = rng.choice(geom[0][z])[0]
                start[z], start[j], z = start[j], E, j
            with self.subTest(h=h, w=w, tile=tile, start=start, goal=goal):
                paths = [search(geom, start, goal, 10**6, 10**6) for search in (sv._box_path, sv._box_path_lc)]
                prices = []
                for path in paths:
                    cells, price = start[:], 0
                    for a, b in zip(path, path[1:]):
                        price += dict(geom[0][a])[b]    # KeyError - шаг не в соседнюю клетку
                        cells[a], cells[b] = cells[b], E
                    self.assertEqual(cells, goal)
                    prices.append(price)
                self.assertEqual(prices[0], prices[1])
                moved += prices[0] > 0
        self.assertGreater(moved, 50)


class TestSolve(unittest.TestCase):
    def test_hardest_3x3(self):
        """Поля до 9 клеток решаются перебором: самые трудные расположения 3 x 3 - за оптимальный 31 ход"""
        costs = np.array([1, 1, 1, 1])
        for rows in ([[8, 6, 7], [2, 5, 4], [3, E, 1]], [[6, 4, 7], [8, 5, E], [3, 2, 1]]):
            field = np.array(rows)
            moves = sv.solve(field, costs)
            self.assertEqual(len(moves), 31)
            self.assertEqual(ch.check_order(field, costs, moves).target, 800 - 31)
            self.assertEqual(sv.answer_method, 'Перебор всех расположений (оптимум)')

    def test_answer_method(self):
        """На одной линии пустая клетка может остановиться внутри поля. У собранного поля ходов нет."""
        costs = np.array([1, 1, 1, 1])
        self.assertEqual(ch.check_order(np.array([[1, E, 2]]), costs, sv.solve(np.array([[1, E, 2]]), costs)).target,
                         200 - 1)
        self.assertEqual(sv.answer_method, 'Выбор положения пустой клетки на одной линии')
        line = np.array([[E, 1, 3, 2, 4]])
        self.assertEqual(sv.solve(line, costs), [[1, ud.LEFT_IVAL]])
        self.assertEqual(sv.answer_method, 'Выбор положения пустой клетки на одной линии')
        for rows, cols in ((1, 3), (4, 5)):
            solved = np.array(list(range(1, rows * cols)) + [E]).reshape(rows, cols)
            with self.subTest(rows=rows, cols=cols):
                self.assertEqual(sv.solve(solved, costs), [])
                self.assertEqual(sv.answer_method, sv.NO_MOVES_METHOD)

    def test_not_worse_than_full_or_nothing(self):
        """Обрезка до лучшего префикса не хуже ни полной сборки, ни пустого ORDER"""
        rng = random.Random(3)
        for _ in range(50):     # с распутыванием полей до 25 x 25 каждое поле решается дольше
            rows, cols = rng.randint(2, 7), rng.randint(2, 7)
            field = random_field(rng, rows, cols)
            costs = np.array([rng.randint(0, 60) for _ in range(4)])
            full = ch.check_order(field, costs, sv.construct(field, costs)).target
            got = ch.check_order(field, costs, sv.solve(field, costs)).target
            self.assertGreaterEqual(got, max(full, ud.TILE_REWARD * ch.count_placed(field)))

    def test_polish_both_searches(self):
        """Короткие решения доводятся поиском с конфликтами в линиях и без них, берётся лучшее: на этом поле
        4 x 4 без конфликтов выходит F 1324, с ними 1319 (из-за этого F упала после 4627cb5)"""
        field = np.array([[13, 11, 1, 10], [4, 12, 6, 15], [9, 14, 5, 3], [8, E, 7, 2]])
        costs = np.array([2, 1, 1, 1])
        self.assertGreaterEqual(ch.check_order(field, costs, sv._solve_general(field, costs)).target, 1324)

    def test_unsolvable_optimum(self):
        """Нерешаемое поле 4 x 4 (поле Миши): точный оптимум 1357 (проверен отдельным решателем на C) - раньше
        его давал лучевой поиск к расположениям "одна фишка в углу", теперь точный поиск; до них было 1346"""
        field = np.array([[15, 6, 8, 12], [1, 9, 4, 7], [11, E, 5, 2], [13, 10, 14, 3]])
        costs = np.array([2, 1, 1, 1])
        self.assertEqual(ch.check_order(field, costs, sv.solve(field, costs)).target, 1357)

    def test_cheap_tiles(self):
        """Жадная установка: ходы корректны, закреплённые клетки заняты своими фишками,
        на случайном 30 x 30 F заметно больше нуля (решение без поисков по очереди: с ними, всеми вариантами
        по очереди, этот тест шёл больше часа)"""
        rng = random.Random(5)
        field = random_field(rng, 30, 30)
        costs = np.array([1, 1, 1, 1])
        for pay_travel in (True, False):
            board = sv.Board(field, costs)
            board.place_cheap_tiles(pay_travel)
            ch.check_order(field, costs, board.moves)
            self.assertTrue(all(board.cells[i] == i+1 for i in range(board.size-1) if board.locked[i]))
        self.assertGreater(ch.check_order(field, costs, sv.solve(field, costs, rounds=False)).target, 8000)

    def test_greedy_orders(self):
        """Жадная установка в другом порядке (_greedy_order): ходы корректны, ответ тот же при том же семени,
        F не меньше, чем без ходов; с множителями 1 порядок - как без них"""
        rng = random.Random(8)
        field = random_field(rng, 12, 12)
        costs = np.array([9, 9, 9, 9])     # полная сборка не окупается
        board, same = sv.Board(field, costs), sv.Board(field, costs)
        board.place_cheap_tiles(True)
        same.place_cheap_tiles(True, [1] * field.size)
        self.assertEqual(board.moves, same.moves)
        nothing = ch.check_order(field, costs, []).target
        for seed in (1, 2):
            moves = sv._greedy_order(field, costs, seed)
            self.assertGreaterEqual(ch.check_order(field, costs, moves).target, nothing)
            self.assertEqual(moves, sv._greedy_order(field, costs, seed))

    def test_already_solved(self):
        field = np.array(list(range(1, 12)) + [E]).reshape(3, 4)
        self.assertEqual(sv.solve(field, np.array([1, 1, 1, 1])), [])

    def test_slide_10(self):
        field = np.array([[1, 2, 3], [4, E, 5]])
        self.assertEqual(ch.check_order(field, np.array([1, 1, 1, 1]), sv.solve(field, np.array([1, 1, 1, 1]))).target, 499)

    def test_line_boards(self):
        """Поле-линейка: решатель выбирает лучшее место для свободной клетки (сверка с перебором)"""
        rng = random.Random(4)
        for _ in range(100):
            n = rng.randint(1, 7)
            vals = list(range(1, n)) + [E]
            rng.shuffle(vals)
            costs = np.array([rng.randint(0, 150) for _ in range(4)])
            for field in (np.array(vals).reshape(1, n), np.array(vals).reshape(n, 1)):
                got = ch.check_order(field, costs, sv.solve(field, costs)).target
                best = max(ch.check_order(field, costs, walk).target for walk in _blank_walks(field))
                self.assertEqual(got, best)


def scrambled_field(rng, rows, cols, steps):
    """Собранное поле, перемешанное случайными ходами (свободная клетка не шагает сразу назад)"""
    field = np.array(list(range(1, rows*cols)) + [E]).reshape(rows, cols)
    r, c, back = rows-1, cols-1, None
    for _ in range(steps):
        dr, dc = rng.choice([(a, b) for a, b in ((-1, 0), (1, 0), (0, -1), (0, 1))
                             if 0 <= r+a < rows and 0 <= c+b < cols and (a, b) != back])
        field[r, c], field[r+dr, c+dc] = field[r+dr, c+dc], E
        r, c, back = r+dr, c+dc, (-dr, -dc)
    return field


class TestUnwind(unittest.TestCase):
    def check_unwind(self, field, costs):
        """Распутывание: ходы корректны, расстояния фишек до мест сокращаются больше чем вдвое"""
        self.assertTrue(sv.nearly_solved(field))
        board = sv.Board(field, costs)
        sv.unwind(board)
        result = ch.check_order(field, costs, board.moves)
        self.assertTrue(np.array_equal(result.final_field, np.array(board.cells).reshape(field.shape)))
        self.assertLess(sv.full_solve_bounds(result.final_field, costs)[0],
                        0.4 * sv.full_solve_bounds(field, costs)[0])

    def test_scrambled(self):
        """Перемешанные поля 6 x 6: решение с распутыванием дешевле обычного"""
        rng = random.Random(21)
        costs = np.array([1, 1, 1, 1])
        general = total = 0
        for _ in range(4):
            field = scrambled_field(rng, 6, 6, 60)
            self.check_unwind(field, costs)
            total += ch.check_order(field, costs, sv.solve(field, costs)).cost
            general += ch.check_order(field, costs, sv._solve_general(field, costs)).cost
        self.assertLess(total, 0.9 * general)

    def test_scrambled_large(self):
        """Распутывание полей 10 x 10 и 8 x 12 (случайные цены), перемешанных 300 ходами"""
        rng = random.Random(23)
        self.check_unwind(scrambled_field(rng, 10, 10, 300), np.array([1, 1, 1, 1]))
        self.check_unwind(scrambled_field(rng, 8, 12, 300), np.array([2, 1, 1, 3]))

    def test_zero_cost_stops(self):
        """При нулевой цене хода вверх расположение повторяется (после начала пути оценка может вырасти),
        и без проверки повтора распутывание шло бы по кругу бесконечно"""
        field = np.array([[25, 44, 10, 28, 38], [41, 2, 8, 23, 7], [42, 32, 35, 5, 14], [16, 19, 22, 1, 18],
                          [3, 20, 12, 36, 15], [31, 39, 30, 37, 43], [21, 24, 9, 11, E], [13, 4, 26, 27, 33],
                          [17, 29, 6, 34, 40]])
        costs = np.array([0, 1, 60, 3])
        search, calls = sv._unwind_search, []

        def counted(*args):
            calls.append(1)
            self.assertLess(len(calls), 2000, 'распутывание не останавливается')
            return search(*args)
        sv._unwind_search = counted
        try:
            board = sv.Board(field, costs)
            sv.unwind(board)
        finally:
            sv._unwind_search = search
        result = ch.check_order(field, costs, board.moves)
        self.assertTrue(np.array_equal(result.final_field, np.array(board.cells).reshape(field.shape)))

    def test_random_board_skipped(self):
        """Случайные поля распутывание не пробует (у 10 x 10 фишки смещены в среднем на 6,6 клетки, у 4 x 4 -
        на 2,5, как и у перемешанного поля побольше), перемешанные ходами от собранного - пробует"""
        rng = random.Random(22)
        self.assertFalse(sv.nearly_solved(random_field(rng, 10, 10)))
        self.assertFalse(any(sv.nearly_solved(random_field(rng, 4, 4)) for _ in range(30)))
        self.assertTrue(sv.nearly_solved(scrambled_field(rng, 10, 10, 300)))
        self.assertTrue(sv.nearly_solved(scrambled_field(rng, 5, 5, 40)))


class TestBeam(unittest.TestCase):
    def test_solves_6x6(self):
        """Лучевой поиск сам собирает случайное поле 6 x 6, и ходов у него на треть меньше, чем у сборки
        по линиям с переоптимизацией"""
        field = random_field(random.Random(2), 6, 6)
        costs = np.array([1, 1, 1, 1])
        board = sv.Board(field, costs)
        sv.beam(board, 100_000)
        self.assertEqual(ch.check_order(field, costs, board.moves).placed, 35)
        built = sv.polish(field, costs, sv.construct(field, costs))
        self.assertLess(len(board.moves), 0.75 * len(built))

    def test_small_boards(self):
        """Малые поля, нерешаемые тоже, с разными ценами (и нулевыми): поиск кончается, ходы корректны,
        и после него сборка ставит на места все фишки (у нерешаемого поля - все, кроме одной)"""
        rng = random.Random(21)
        for _ in range(12):
            rows, cols = rng.randint(2, 5), rng.randint(3, 6)
            field = random_field(rng, rows, cols)
            costs = np.array([rng.choice([0, 1, 2, 4]) for _ in range(4)])
            with self.subTest(field=field.tolist(), costs=costs.tolist()):
                board = sv.Board(field, costs)
                sv.beam(board, 50_000)
                moves = board.moves + sv.construct(np.array(board.cells).reshape(rows, cols), costs)
                want = rows*cols-1 if ch.is_solvable(field) else rows*cols-2
                self.assertEqual(ch.check_order(field, costs, moves).placed, want)


    def test_defect(self):
        """Нерешаемое поле: поиск к расположению "фишка клетки x в правом нижнем углу, свободная клетка в x"
        доходит до конца, на местах все фишки, кроме этой"""
        rng = random.Random(22)
        boards = 0
        while boards < 3:
            field = random_field(rng, 4, 5)
            if ch.is_solvable(field):
                continue
            boards += 1
            costs = np.array([rng.randint(1, 5) for _ in range(4)])
            for x in sv.defect_cells(field, costs)[:2]:
                with self.subTest(field=field.tolist(), costs=costs.tolist(), x=x):
                    board = sv.Board(field, costs)
                    sv.beam(board, defect=x)
                    self.assertEqual(ch.check_order(field, costs, board.moves).placed, 18)
                    self.assertEqual((board.cells[19], board.blank), (x+1, x))

    def test_far_even(self):
        """Поле 10 x 10: обычный поиск застревает, поставив 62 фишки (при ценах 2 1 1 1 - всего 8: свободная клетка
        уходит к нижнему краю), а с добавкой far (и оценкой без цен направлений even) доходит почти до конца.
        При ценах 1 1 1 1 even ничего не меняет"""
        rng = random.Random(4004)
        field = random_field(rng, 10, 10)
        while not ch.is_solvable(field):
            field = random_field(rng, 10, 10)
        for costs, plain_most in (([1, 1, 1, 1], 70), ([2, 1, 1, 1], 30)):
            costs = np.array(costs)
            with self.subTest(costs=costs.tolist()):
                runs = []
                for kw in ({}, {'far': 0.1, 'even': True}, {'far': 0.1}):
                    board = sv.Board(field, costs)
                    sv.beam(board, **kw)
                    runs.append((ch.check_order(field, costs, board.moves).placed, board.moves))
                self.assertLess(runs[0][0], plain_most)
                self.assertGreaterEqual(runs[1][0], 90)
                if costs.max() == 1:
                    self.assertEqual(runs[1][1], runs[2][1])

    @unittest.skipIf(sv.fastbeam is None, 'нет numba')
    def test_fast_beam(self):
        """Лучевой поиск в машинном коде (fastbeam) делает те же ходы, что на numpy: разные цены, far, pull, even,
        нерешаемое поле, закреплённые клетки, разнообразие лучей, строки длиннее 62 клеток, частая смена поколений
        множества бывших расположений"""
        rng = random.Random(1)

        def field_of(rows, cols, solvable=True, solved_rows=0):
            while True:
                rest = list(range(solved_rows * cols + 1, rows * cols)) + [E]
                rng.shuffle(rest)
                field = np.array(list(range(1, solved_rows * cols + 1)) + rest).reshape(rows, cols)
                if ch.is_solvable(field) == solvable:
                    return field

        unsolvable = field_of(6, 7, solvable=False)
        spread = dict(spread=64, far=0.1, pull=1.0, even=True, max_width=2500)
        cases = [(field_of(5, 5), [1, 1, 1, 1], 0, {}),
                 (field_of(10, 10), [2, 1, 1, 1], 0, dict(far=0.2, pull=0.5, even=True)),
                 (field_of(10, 10), [0, 1, 2, 5], 0, dict(far=0.1, pull=0.25)),
                 (unsolvable, [1, 1, 1, 1], 0, dict(defect=sv.defect_cells(unsolvable, np.array([1, 1, 1, 1]))[0])),
                 (field_of(9, 9, solved_rows=2), [1, 1, 1, 1], 2, {}),
                 (field_of(17, 17), [1, 1, 1, 1], 0, spread),
                 (field_of(4, 70), [1, 1, 1, 1], 0, {}),
                 (field_of(10, 10), [1, 1, 1, 1], 0, dict(generation=3)),
                 (field_of(16, 16), [1, 1, 1, 1], 0, dict(spread, generation=3)),
                 (field_of(20, 20), [2, 1, 1, 1], 0, dict(reach=6, spread=16, even=True, stall=200, max_width=300)),
                 (field_of(12, 12), [1, 3, 1, 2], 0, dict(reach=4, stall=100))]
        for field, costs, locked, kw in cases:
            costs = np.array(costs)
            shown = {k: v for k, v in kw.items() if k != 'defect'}
            with self.subTest(shape=field.shape, costs=costs.tolist(), **shown):
                kw = dict(kw)
                generation = kw.pop('generation', sv.BEAM_SEEN_GENERATION)
                runs = []
                for fast in (False, True):
                    board = sv.Board(field, costs)
                    for x in range(locked * field.shape[1]):
                        board.locked[x] = 1
                    with mock.patch.object(sv, 'FAST_BEAM', fast), \
                            mock.patch.object(sv, 'BEAM_SEEN_GENERATION', generation):
                        sv.beam(board, **kw)
                    runs.append(board.moves)
                self.assertGreater(len(runs[0]), 0)
                self.assertEqual(runs[1], runs[0])

    def test_reach_beam(self):
        """Лучевой поиск по близким фишкам (_reach_beam) на поле, где полная сборка не окупается: ходы корректны,
        ставит больше фишек, чем жадная установка, и F больше"""
        rng = random.Random(60)
        cells = list(range(1, 60 * 60)) + [E]
        rng.shuffle(cells)
        field, costs = np.array(cells).reshape(60, 60), np.array([2, 2, 2, 2])
        with mock.patch.object(sv, 'REACH_WIDTH', 300):
            found = sv._reach_beam(field, costs, 36)
        greedy = ch.check_order(field, costs, sv._greedy_order(field, costs, 1)).target
        scores = [ch.check_order(field, costs, moves).target for moves in found]
        self.assertEqual(len(found), 2)
        self.assertGreater(max(scores), greedy)

    @unittest.skipUnless(sv.gpubeam is not None and sv.gpubeam.available(), 'нет видеокарты (numba-cuda, cupy)')
    def test_gpu_beam(self):
        """Лучевой поиск на видеокарте (gpubeam) делает те же ходы, что в машинном коде: разные цены, far, pull,
        even, нерешаемое поле, закреплённые клетки, разнообразие лучей, строки длиннее 62 клеток, частая смена
        поколений множества бывших расположений, расстояние в оценке не больше reach (и stall). Луч узкий: так проверка идёт и в симуляторе
        (NUMBA_ENABLE_CUDASIM=1), хоть и минуты"""
        rng = random.Random(7)

        def field_of(rows, cols, solvable=True, solved_rows=0):
            while True:
                rest = list(range(solved_rows * cols + 1, rows * cols)) + [E]
                rng.shuffle(rest)
                field = np.array(list(range(1, solved_rows * cols + 1)) + rest).reshape(rows, cols)
                if ch.is_solvable(field) == solvable:
                    return field

        unsolvable = field_of(5, 6, solvable=False)
        cases = [(field_of(5, 5), [1, 1, 1, 1], 0, dict(max_width=24)),
                 (field_of(8, 8), [2, 1, 1, 1], 0, dict(far=0.2, pull=0.5, even=True, max_width=32)),
                 (field_of(7, 7), [0, 1, 2, 5], 0, dict(far=0.1, pull=0.25, max_width=24)),
                 (unsolvable, [1, 1, 1, 1], 0, dict(defect=sv.defect_cells(unsolvable, np.array([1, 1, 1, 1]))[0],
                                                    max_width=24)),
                 (field_of(7, 7, solved_rows=2), [1, 1, 1, 1], 2, dict(max_width=24)),
                 (field_of(9, 9), [1, 1, 1, 1], 0, dict(spread=4, far=0.1, pull=1.0, even=True, max_width=32)),
                 (field_of(3, 70), [1, 1, 1, 1], 0, dict(max_width=8)),
                 (field_of(6, 6), [1, 1, 1, 1], 0, dict(generation=3, max_width=24)),
                 (field_of(9, 9), [1, 2, 1, 3], 0, dict(reach=3, stall=300, spread=4, even=True, max_width=24))]
        for field, costs, locked, kw in cases:
            costs = np.array(costs)
            shown = {k: v for k, v in kw.items() if k != 'defect'}
            with self.subTest(shape=field.shape, costs=costs.tolist(), **shown):
                kw = dict(kw, states=10**9)
                generation = kw.pop('generation', sv.BEAM_SEEN_GENERATION)
                runs = []
                for gpu in (False, True):
                    board = sv.Board(field, costs)
                    for x in range(locked * field.shape[1]):
                        board.locked[x] = 1
                    with mock.patch.object(sv, 'GPU_BEAM', gpu), mock.patch.object(sv, 'GPU_BEAM_MIN_WIDTH', 0), \
                            mock.patch.object(sv, 'BEAM_SEEN_GENERATION', generation):
                        sv.beam(board, gpu=gpu, **kw)
                    runs.append(board.moves)
                self.assertGreater(len(runs[0]), 0)
                self.assertEqual(runs[1], runs[0])

    @unittest.skipUnless(sv.gpubeam is not None and sv.gpubeam.available(), 'нет видеокарты (numba-cuda, cupy)')
    def test_gpu_beam_adapt(self):
        """Луч с шириной к сроку (beam(..., until)) на видеокарте делает те же ходы, что в машинном коде, когда ширина
        меняется одинаково (здесь - по числу ходов, после каждого хода): уже и шире начальной, с разнообразием
        (в зоне - ширина / spread) и без него"""
        rng = random.Random(11)
        schedule = [24, 9, 17, 3, 32, 12]

        def step(self, done, states):
            self.limit = min(self.width, schedule[done // 5 % len(schedule)])
            return self.limit

        cases = [((6, 6), [1, 1, 1, 1], dict(max_width=32)),
                 ((8, 8), [2, 1, 1, 3], dict(spread=4, far=0.1, pull=0.5, even=True, max_width=32))]
        for (rows, cols), costs, kw in cases:
            field = random_field(rng, rows, cols)
            costs = np.array(costs)
            with self.subTest(shape=field.shape, **kw):
                runs = []
                for gpu in (False, True):
                    board = sv.Board(field, costs)
                    with mock.patch.object(sv, 'GPU_BEAM', gpu), mock.patch.object(sv, 'GPU_BEAM_MIN_WIDTH', 0), \
                            mock.patch.object(sv, 'FAST_BEAM_BATCH', 1), mock.patch.object(sv, 'GPU_BEAM_BATCH', 1), \
                            mock.patch.object(sv._WidthAdapt, 'step', step):
                        sv.beam(board, gpu=gpu, states=10**9, until=(time.monotonic() + 10**6, 20, 2), **kw)
                    runs.append(board.moves)
                self.assertGreater(len(runs[0]), 0)
                self.assertEqual(runs[1], runs[0])

    def test_gpu_fit_width(self):
        """Луч на видеокарте, который не помещается в её память за вычетом GPU_MEMORY_RESERVE, сужается до наибольшей
        ширины, которая помещается. Если помещается - ширина та же; если объём неизвестен (симулятор, подменённый
        бэкенд, отказ драйвера) или не помещается даже ширина 1 - тоже: выделение откажет, как без подбора"""
        rows = cols = 20
        cells, zones = rows * cols, -(-rows // sv.BEAM_ZONE) * -(-cols // sv.BEAM_ZONE)
        card = 2 * 2**30
        backend = mock.Mock()
        backend.memory_bytes.return_value = card
        budget = card - sv.GPU_MEMORY_RESERVE
        with mock.patch.object(sv, 'gpu_backend', return_value=backend):
            fit, memory = sv._gpu_fit_width(1_000_000, cells, rows, cols, zones)
            self.assertEqual(memory, card)
            self.assertLess(fit, 1_000_000)
            self.assertLessEqual(sv.gpu_beam_bytes(cells, rows, cols, fit, zones), budget)
            self.assertGreater(sv.gpu_beam_bytes(cells, rows, cols, fit + 1, zones), budget)
            self.assertEqual(sv._gpu_fit_width(fit, cells, rows, cols, zones), (fit, card))
            backend.memory_bytes.return_value = 2**20
            self.assertEqual(sv._gpu_fit_width(1_000_000, cells, rows, cols, zones), (1_000_000, 2**20))
            for memory in (None, mock.Mock()):
                backend.memory_bytes.return_value = memory
                self.assertEqual(sv._gpu_fit_width(1_000_000, cells, rows, cols, zones), (1_000_000, None))
            backend.memory_bytes.side_effect = RuntimeError('отказ драйвера')
            self.assertEqual(sv._gpu_fit_width(1_000_000, cells, rows, cols, zones), (1_000_000, None))

    def test_gpu_beam_narrowed_to_memory(self):
        """beam(..., gpu=True) передаёт лучу на видеокарте суженную ширину: квота зоны и ширина к сроку (until) -
        от неё, а о сужении сообщается (из работника без журнала хода решения - в stderr)"""
        field = random_field(random.Random(5), 20, 20)
        rows, cols = field.shape
        zones = -(-rows // sv.BEAM_ZONE) * -(-cols // sv.BEAM_ZONE)
        backend = mock.Mock(MAXLINE=128)
        backend.memory_bytes.return_value = sv.GPU_MEMORY_RESERVE + sv.gpu_beam_bytes(rows * cols, rows, cols, 6000,
                                                                                       zones)
        seen, signature = {}, inspect.signature(sv._gpu_levels)     # до подмены _gpu_levels

        def levels(*args, **kw):
            bound = signature.bind(*args, **kw)
            seen.update(width=bound.arguments['width'], cap=bound.arguments['cap'], adapt=bound.arguments['adapt'])
            return bound.arguments['best']

        errors = io.StringIO()
        with mock.patch.object(sv, 'gpu_ready', return_value=True), \
                mock.patch.object(sv, 'gpu_backend', return_value=backend), \
                mock.patch.object(sv, '_gpu_levels', levels), mock.patch.object(sv, 'progress', None), \
                redirect_stderr(errors):
            sv.beam(sv.Board(field, np.array([1, 1, 1, 1])), states=10**12, max_width=20_000, spread=32, gpu=True,
                    until=(time.monotonic() + 10**6, 20_000, 10_000))
        self.assertEqual(seen['width'], 6000)
        self.assertEqual(seen['cap'], 6000 // 32)
        self.assertEqual(seen['adapt'][1:3], (6000, 6000))
        self.assertIn('луч сужен под память карты', errors.getvalue())
        self.assertIn('ширина 20000 -> 6000', errors.getvalue())

    def test_beam_commit(self):
        """Общее начало путей beam, записанное ходами (_commit_parents, здесь - после каждой пачки ходов: по
        BEAM_COMMIT_LEVELS или по BEAM_COMMIT_STATES), не меняет ходов: на numpy и в машинном коде, с разнообразием
        и с pull (лучшее - не на последнем уровне)"""
        rng = random.Random(3)
        cases = [((10, 10), dict(far=0.2, pull=0.5, even=True)),
                 ((17, 17), dict(spread=64, far=0.1, pull=1.0, even=True, max_width=2500)),
                 ((12, 12), {})]
        commit = sv._commit_parents
        for (rows, cols), kw in cases:
            while True:
                rest = list(range(1, rows * cols)) + [E]
                rng.shuffle(rest)
                field = np.array(rest).reshape(rows, cols)
                if ch.is_solvable(field):
                    break
            for fast in (False, True):
                with self.subTest(shape=field.shape, fast=fast, **kw):
                    runs, committed, counts = [], [], []
                    for levels, states in ((10 ** 9, 10 ** 18), (1, 10 ** 18), (10 ** 9, 1)):
                        board = sv.Board(field, np.array([1, 1, 1, 1]))
                        with mock.patch.object(sv, 'FAST_BEAM', fast), \
                                mock.patch.object(sv, 'BEAM_COMMIT_LEVELS', levels), \
                                mock.patch.object(sv, 'BEAM_COMMIT_STATES', states), \
                                mock.patch.object(sv, '_commit_parents',
                                                  lambda *a: committed.append(commit(*a)) or committed[-1]):
                            sv.beam(board, **kw)
                        runs.append(board.moves)
                        counts.append(len(committed))
                    self.assertGreater(len(runs[0]), 100)
                    self.assertGreater(max(committed), 0)
                    # пачки ходов в машинном коде - по времени, поэтому записей бывает по-разному
                    self.assertEqual(counts[0], 0)
                    self.assertGreater(min(counts[1], counts[2] - counts[1]), 0)
                    self.assertEqual(runs[1], runs[0])
                    self.assertEqual(runs[2], runs[0])

    def test_beam_levels(self):
        """Поиск с levels проходит столько ходов (на numpy и в машинном коде - одни и те же) и возвращает их число,
        без levels - до конца"""
        rng = random.Random(4)
        field, costs = random_field(rng, 12, 12), np.array([1, 1, 1, 1])
        runs = []
        for fast in (False, True):
            with self.subTest(fast=fast), mock.patch.object(sv, 'FAST_BEAM', fast):
                board = sv.Board(field, costs)
                self.assertEqual(sv.beam(board, spread=16, levels=37), 37)
                self.assertLessEqual(len(board.moves), 37)
                runs.append(board.moves)
        self.assertEqual(runs[1], runs[0])
        self.assertGreater(sv.beam(sv.Board(field, costs)), 37)

    def test_beam_until(self):
        """Поиск со сроком (until): срок прошёл - с самого начала наименьшая ширина (ходы те же, что у луча такой
        ширины), срок далеко - самая большая (те же, что без срока); без numba ширина - начальная"""
        rng = random.Random(6)
        field, costs = random_field(rng, 12, 12), np.array([1, 1, 1, 1])
        kw = dict(states=10**9, far=0.1, pull=1.0, even=True)

        def moves(**more):
            board = sv.Board(field, costs)
            sv.beam(board, **kw, **more)
            return board.moves

        with mock.patch.object(sv, 'BEAM_ADAPT_SECONDS', 0.0):
            self.assertEqual(moves(max_width=200, until=(0.0, 120, 50)), moves(max_width=50))
            self.assertEqual(moves(max_width=200, until=(time.monotonic() + 86400, 200, 50)), moves(max_width=200))
            self.assertNotEqual(moves(max_width=200), moves(max_width=50))
            with mock.patch.object(sv, 'FAST_BEAM', False):
                self.assertEqual(moves(max_width=200, until=(0.0, 120, 50)), moves(max_width=120))

    def test_adapt_speed(self):
        """Скорость для пересчёта ширины луча к сроку - медиана трёх последних замеров: один медленный замер
        (в начале луча или посреди поиска) её не меняет, два подряд - меняют; пока замеров меньше трёх, в счёт
        и скорость, при которой начальная ширина как раз успевает"""
        speeds = [4.0]
        self.assertEqual([sv._adapt_speed(speeds, per) for per in (9.0, 1.0, 1.0, 9.0, 1.0, 1.0, 9.0, 9.0)],
                         [4.0, 4.0, 1.0, 1.0, 1.0, 1.0, 1.0, 9.0])

    def test_lis_tables_reuse_two_lengths(self):
        """Повторное чтение сохраняет длину в кэше, третья длина вытесняет самую давно использованную."""
        sv._lis_tables.cache_clear()
        self.addCleanup(sv._lis_tables.cache_clear)
        three, four = sv._lis_tables(3), sv._lis_tables(4)
        self.assertIs(sv._lis_tables(3), three)
        sv._lis_tables(5)
        self.assertIs(sv._lis_tables(3), three)
        self.assertIsNot(sv._lis_tables(4), four)

    def test_out_of_line(self):
        """Сколько своих фишек выйдут из линии (все, кроме самой длинной возрастающей цепочки) - как простым
        перебором: в линиях до 16 клеток (по таблице переходов), 17-62 (битами) и длиннее"""
        rng = np.random.default_rng(5)
        for length in (1, 2, 5, 12, 13, 16, 17, 30, 62, 63, 80):
            vals = np.full((60, length), length)
            for line in vals:
                own = rng.integers(0, length + 1)
                line[rng.choice(length, own, replace=False)] = rng.choice(length, own, replace=False)
            want = []
            for line in vals:
                seq = [x for x in line if x < length]
                chain = [1] * len(seq)
                for i in range(len(seq)):
                    for j in range(i):
                        if seq[j] < seq[i]:
                            chain[i] = max(chain[i], chain[j] + 1)
                want.append(len(seq) - max(chain, default=0))
            with self.subTest(length=length):
                keys = sv._line_keys(length)[vals].T
                self.assertEqual(sv._out_of_line(keys, sv._lis_tables(length)).tolist(), want)

    def test_line_memo(self):
        """Запомненные ответы по хешам линий: находятся все запомненные (и после роста таблицы), хеш 0 (линия
        без своих фишек) - с ответом 0, других нет"""
        rng = np.random.default_rng(6)
        codes = np.unique(rng.integers(1, 2**63, 20000, dtype=np.int64).astype(np.uint64))
        vals = rng.integers(0, 60, len(codes))
        memo = sv._LineMemo()
        for part in np.array_split(np.arange(len(codes)), 7):
            memo.put(codes[part], vals[part])
        other = rng.integers(1, 2**63, 100, dtype=np.int64).astype(np.uint64)
        got, known = memo.get(np.concatenate((codes, np.zeros(1, np.uint64), other)))
        self.assertEqual(got[:len(codes)].tolist(), vals.tolist())
        self.assertEqual((got[len(codes)], known[len(codes)]), (0, True))
        self.assertTrue(known[:len(codes)].all())
        self.assertFalse(known[len(codes) + 1:].any())

    def test_code_set(self):
        """Множество хешей расположений: находятся все добавленные в нынешнем и прошлом поколении, других нет;
        через BEAM_SEEN_GENERATION ходов (level) забывается позапрошлое поколение; после release таблицы снова
        из нулей и переходят к следующему множеству того же размера"""
        rng = np.random.default_rng(7)
        codes = np.unique(rng.integers(1, 2**63, 40_000, dtype=np.int64).astype(np.uint64))
        other = np.setdiff1d(rng.integers(1, 2**63, 1000, dtype=np.int64).astype(np.uint64), codes)
        parts = np.array_split(codes, 4)
        with mock.patch.object(sv, 'BEAM_SEEN_GENERATION', 4), mock.patch.object(sv._CodeSet, 'spare', None):
            seen = sv._CodeSet(2000)
            self.assertGreaterEqual(seen.tables.shape[1] * seen.LOAD, 5 * 2000)
            for done in range(16):
                seen.level(done)
                if done % 4 == 0:
                    self.assertFalse(seen.contains(parts[done // 4]).any())
                    seen.add(parts[done // 4][:5000])
                    seen.add(parts[done // 4][5000:])
                generation = done // 4
                self.assertTrue(seen.contains(parts[generation]).all())
                if generation:
                    self.assertTrue(seen.contains(parts[generation - 1]).all())
                if generation > 1:
                    self.assertFalse(seen.contains(parts[generation - 2]).any())
                self.assertFalse(seen.contains(other).any())
            tables = seen.tables
            seen.release()
            self.assertIs(sv._CodeSet.spare, tables)
            self.assertFalse(tables.any())
            self.assertIs(sv._CodeSet(2000).tables, tables)

    @unittest.skipIf(sv.fastbeam is None, 'нет numba')
    def test_code_set_fit(self):
        """Таблицы под большую ширину (fit): хеши обоих поколений находятся и после роста, других нет, новые
        добавляются как обычно, поколения сменяются как прежде; под ширину, которая уже помещается, - те же таблицы"""
        rng = np.random.default_rng(8)
        codes = np.unique(rng.integers(1, 2**63, 30_000, dtype=np.int64).astype(np.uint64))
        other = np.setdiff1d(rng.integers(1, 2**63, 1000, dtype=np.int64).astype(np.uint64), codes)
        old, new, more = np.array_split(codes, 3)
        with mock.patch.object(sv, 'BEAM_SEEN_GENERATION', 4), mock.patch.object(sv._CodeSet, 'spare', None):
            seen = sv._CodeSet(100)
            seen.add(old)
            seen.level(4)       # новое поколение: old - в прошлом
            seen.add(new)
            tables = seen.tables
            self.assertFalse(seen.fit(100))
            self.assertIs(seen.tables, tables)
            self.assertTrue(seen.fit(20_000))
            self.assertGreaterEqual(seen.tables.shape[1] * seen.LOAD, 5 * 20_000)
            self.assertTrue(seen.contains(old).all())
            self.assertTrue(seen.contains(new).all())
            self.assertFalse(seen.contains(other).any())
            seen.add(more)
            self.assertTrue(seen.contains(more).all())
            seen.level(8)       # позапрошлое поколение (old) забывается
            self.assertFalse(seen.contains(old).any())
            self.assertTrue(seen.contains(new).all() and seen.contains(more).all())

    @unittest.skipIf(sv.fastbeam is None, 'нет numba')
    def test_beam_until_tables_grow(self):
        """Луч с шириной к сроку: таблицы бывших расположений сначала - под начальную ширину и растут вместе с ней
        (_CodeSet.fit), а ходы те же, что с таблицами сразу под все строки S. Ширина - по числу ходов (100, потом
        3000), по ходу за вызов fastbeam - чтобы не зависеть от замеров времени"""
        rng = random.Random(8)
        field, costs = random_field(rng, 12, 12), np.array([1, 1, 1, 1])
        fit, grown = sv._CodeSet.fit, []

        def spy(seen, width):
            out = fit(seen, width)
            grown.append(out)
            return out

        def step(adapt, done, states):
            adapt.limit = 100 if done < 20 else 3000
            return adapt.limit

        class Whole(sv._CodeSet):
            """Таблицы сразу под наибольшую ширину луча, как до fit"""
            def __init__(self, width):
                super().__init__(3000)

        def moves(code_set):
            board = sv.Board(field, costs)
            with mock.patch.object(sv._CodeSet, 'spare', None), mock.patch.object(sv, '_CodeSet', code_set), \
                    mock.patch.object(code_set, 'fit', spy), mock.patch.object(sv, 'FAST_BEAM_BATCH', 1), \
                    mock.patch.object(sv._WidthAdapt, 'step', step):
                sv.beam(board, states=10**9, max_width=3000, far=0.1, pull=1.0, even=True,
                        until=(time.monotonic() + 86400, 100, 50))
            return board.moves

        whole = moves(Whole)
        self.assertNotIn(True, grown)
        grown.clear()
        self.assertEqual(moves(sv._CodeSet), whole)
        self.assertIn(True, grown)
        self.assertGreater(len(whole), 20)


class TestMiddle(unittest.TestCase):
    def test_middle(self):
        """Края поля 7 x 7 - сборкой по линиям, середина 4 x 4 - отдельным полем (точным поиском): ходы
        корректны, на местах все фишки, какие можно"""
        rng = random.Random(41)
        for costs in ([1, 1, 1, 1], [2, 1, 1, 1]):
            field = random_field(rng, 7, 7)
            costs = np.array(costs)
            with self.subTest(field=field.tolist(), costs=costs.tolist()):
                result = ch.check_order(field, costs, sv.solve_middle(field, costs, 16))
                self.assertEqual(result.placed, 48 if ch.is_solvable(field) else 47)


class TestRounds(unittest.TestCase):
    def test_rounds(self):
        """Лучевые поиски по оставшейся области по очереди со сборкой линий (на 7 x 7 - с области 4 x 4): ходы
        корректны, на местах все фишки, какие можно; на 12 x 12 ходов меньше, чем при сборке по линиям"""
        rng = random.Random(41)
        for rows, costs, start in ((7, [1, 1, 1, 1], 16), (7, [2, 1, 1, 1], 16), (12, [1, 1, 1, 1], sv.ROUNDS_CELLS)):
            field = random_field(rng, rows, rows)
            costs = np.array(costs)
            with self.subTest(field=field.tolist(), costs=costs.tolist()):
                moves = sv.solve_rounds(field, costs, start)
                result = ch.check_order(field, costs, moves)
                self.assertEqual(result.placed, rows*rows - (1 if ch.is_solvable(field) else 2))
                if rows == 12:
                    self.assertLess(len(moves), 0.85 * len(sv.construct(field, costs)))

    def test_sweeps(self):
        """Поиски по очереди с возвратом свободной клетки в угол области или к центру беспорядка (на 12 x 12 -
        со всего поля): ходы корректны, на местах все фишки, какие можно; без возвратов - те же ходы, что у обычного
        варианта"""
        rng = random.Random(43)
        for rows, costs in ((12, [1, 1, 1, 1]), (12, [2, 1, 1, 1]), (9, [1, 3, 1, 2])):
            field = random_field(rng, rows, rows)
            costs = np.array(costs)
            with self.subTest(field=field.tolist(), costs=costs.tolist()):
                for center in (False, True):
                    moves = sv.solve_rounds(field, costs, field.size, 1, sv.ROUNDS_SWEEPS, center=center)
                    result = ch.check_order(field, costs, moves)
                    self.assertEqual(result.placed, rows*rows - (1 if ch.is_solvable(field) else 2))
                self.assertEqual(sv.solve_rounds(field, costs, field.size, 1, 0),
                                 sv.solve_rounds(field, costs, field.size, 1))

    def test_first(self):
        """Луч первого поиска в first раз шире обычного (и число расположений, и наибольшая ширина), у остальных -
        как обычно (scale); решение корректно, на местах все фишки, какие можно"""
        rng = random.Random(44)
        field, costs = random_field(rng, 12, 12), np.array([1, 1, 1, 1])
        calls = []
        beam = sv.beam

        def logged(board, **kwargs):
            calls.append((kwargs['states'] / (sv.BEAM_STATES_PER_CELL * board.size),
                          kwargs['max_width'] / sv.ROUNDS_MAX_WIDTH))
            beam(board, **kwargs)

        with mock.patch.object(sv, 'beam', side_effect=logged):
            moves = sv.solve_rounds(field, costs, field.size, 2, sv.ROUNDS_SWEEPS, center=True, first=5)
        self.assertEqual(ch.check_order(field, costs, moves).placed, field.size - (1 if ch.is_solvable(field) else 2))
        self.assertGreater(len(calls), 3)
        self.assertEqual(calls[0], (5, 5))
        self.assertEqual(set(calls[1:]), {(2, 2)})

    def test_sweep_target(self):
        """Куда возвращается свободная клетка: первая клетка с фишкой не на месте или ближайшая к центру таких клеток"""
        field = np.array([[1, 2, 3, 4], [5, 7, 6, 8], [9, 10, 12, 11], [13, 14, 15, E]])
        region = sv.Board(field, np.array([1, 1, 1, 1]))
        self.assertEqual(sv._sweep_target(region, False), 5)
        self.assertEqual(sv._sweep_target(region, True), 6)     # центр (1,5; 2): клетки 6 и 10 ближе всех, 6 - первая
        self.assertIsNone(sv._sweep_target(sv.Board(np.array([[1, 2], [3, E]]), np.array([1, 1, 1, 1])), True))

    def test_windows(self):
        """Поиски по очереди с окнами на поздней стадии (ROUNDS_WINDOWS): первое решение - то же, что без окон,
        решения с окнами корректны и ставят на места все фишки, какие можно. Окна до 5 линий, решённые глубже
        (level 1, 2), обходятся не дороже: конечное расположение окна то же, дальше решение идёт так же.
        На поле 12 x 12 окон больше 10 линий не бывает, поэтому решение с окнами до 30 линий совпало бы с решением
        с окнами до 15 и не считается"""
        rng = random.Random(43)
        fields = [random_field(rng, rows, rows) for rows in (12, 12, 10)]
        for field, costs in ((fields[0], [1, 1, 1, 1]), (fields[2], [1, 3, 1, 2])):
            costs = np.array(costs)
            with self.subTest(field=field.tolist(), costs=costs.tolist()):
                plain, *alts = sv.solve_rounds(field, costs, field.size, 1, 0, sv.ROUNDS_WINDOWS)
                self.assertEqual(plain, sv.solve_rounds(field, costs, field.size, 1, 0))
                self.assertEqual(len(alts), len(sv.ROUNDS_WINDOWS))
                (lines1, level1), (lines2, level2) = sv.ROUNDS_WINDOWS[1:]
                self.assertTrue(lines2 > lines1 >= len(field) - 2 and level1 == level2)
                self.assertIsNone(alts[2])
                if costs[1] == 1:
                    self.assertEqual(sv.solve_rounds(field, costs, field.size, 1, 0, (sv.ROUNDS_WINDOWS[2],))[1],
                                     alts[1])
                for alt in alts[:2]:
                    self.assertIsNotNone(alt)
                    self.assertEqual(ch.check_order(field, costs, alt).placed,
                                     field.size - (1 if ch.is_solvable(field) else 2))
                levels = sv.solve_rounds(field, costs, field.size, 1, 0, ((5, 0), (5, 1), (5, 2)))[1:]
                prices = [ch.check_order(field, costs, m).cost for m in levels]
                self.assertEqual(prices, sorted(prices, reverse=True))


class TestBigVariants(unittest.TestCase):
    def test_parallel(self):
        """Способы решения в отдельных процессах дают те же ходы, что по очереди: варианты большого поля (8 x 8:
        середина 4 x 4 отдельным полем, поиски по очереди с обычным лучом со всего поля, втрое более широким
        с области 6 x 6, с возвратом свободной клетки в угол области и к центру беспорядка) и solve целиком
        на нерешаемом поле 5 x 5 с поисками к угловым фишкам в общем плане
        с тем же способом, давшим ответ. При разных ценах в процессах лучи ещё повторяются в исходных ценах,
        поэтому там ответ solve не хуже, чем по очереди"""
        rng = random.Random(3)
        field, costs = random_field(rng, 8, 8), np.array([2, 1, 1, 1])
        variants = [('middle', 16), ('rounds', (1, 64, 0, False, 0)), ('rounds', (3, 36, 0, False, 0)),
                    ('rounds', (1, 64, 4, False, 0)), ('rounds', (1, 64, 4, True, 0))]
        tasks = [('Вариант большого поля', sv._candidates, variant) for variant in variants]
        serial = sv._run(field, costs, tasks)
        small = next(f for f in (random_field(rng, 5, 5) for _ in range(20)) if not ch.is_solvable(f))
        alone = sv.solve(small, costs), sv.answer_method
        reports = []
        sv.progress = lambda text, stage=False: reports.append(text)
        try:
            with sv._pool(3) as pool:
                parallel = sv._run(field, costs, tasks, pool)
            self.assertIn('готово 5 из 5', reports)     # решались в процессах, а не по очереди
            reports.clear()
            sv.workers = 3
            with mock.patch.object(sv, '_run_candidate_plan', wraps=sv._run_candidate_plan) as execute:
                together = sv.solve(small, costs), sv.answer_method
        finally:
            sv.progress, sv.workers = None, 1
        self.assertEqual(parallel, serial)
        for found in parallel:
            for moves in found:     # None - решения с окнами на поздней стадии не было
                if moves is not None:
                    self.assertEqual(ch.check_order(field, costs, moves).placed, 63 if ch.is_solvable(field) else 62)
        execute.assert_called_once()
        plan = execute.call_args.args[2]
        # При разных ценах и нескольких процессах лучи к угловым фишкам повторяются ещё и в исходных ценах
        for kind in ('begin', 'original'):
            self.assertEqual(sum(title == 'Лучевой поиск к фишке в углу' and task == kind for title, task, _ in plan),
                             sv.BEAM_DEFECTS)
        self.assertTrue(any(text.startswith(f'Параллельный поиск ({len(plan)} задач') for text in reports))
        # Повторы в исходных ценах есть только при нескольких процессах, поэтому ответ может отличаться, но не хуже
        # (на этом поле 2162 против 2160, победил повтор)
        self.assertGreaterEqual(ch.check_order(small, costs, together[0]).target,
                                ch.check_order(small, costs, alone[0]).target)

    def test_plan(self):
        """Какие способы решаются: на поле 2 x 9 (точный поиск его не решает), если полная сборка окупается, - все
        лучевые поиски (широкий, очень широкий, "сначала дальние фишки" и они же очень широким лучом), иначе -
        обычный, очень широкий, "сначала дальние фишки" и жадная установка в других порядках.
        На поле 30 x 30 первым начинается вариант поисков по очереди
        с лучом в 12 раз шире со всего поля; на полях 5 x 25 и 14 x 16 (длинная сторона от 16) поиски по очереди
        со всего поля идут с лучом в 3 и 6 раз шире и с разнообразием лучей, а на 10 x 10, 4 x 15
        и 3 x 40 - нет; на поле 50 x 50, где полная сборка не окупилась, поиски по очереди ROUNDS_EDGE_RUNS идут,
        только если они могут обогнать ответ (edge); поиски по очереди с разнообразием лучей (spread), с широким
        первым поиском (first) и с первым поиском по скорости (auto: на 50 x 50 - у самого широкого из spread,
        на 56 x 56 - с обычным лучом) - в конце плана перед жадными установками (в процессах первыми начинаются
        жадные установки, за ними - они, с первого поиска по скорости и самого широкого)"""
        rng = random.Random(8)
        small = next(f for f in (random_field(rng, 2, 9) for _ in range(20)) if ch.is_solvable(f))
        costs = np.array([1, 1, 1, 1])
        plans = []

        reach = []      # варианты 'reach' - отдельно (test_reach_plan), в plans - без них

        def capture(field, costs, tasks, pool=None, on_result=None):
            plans.append([args for _, _, args in tasks if args[0] != 'reach'])
            reach.append([args for _, _, args in tasks if args[0] == 'reach'])
            return [[None] for _ in tasks]

        with mock.patch.object(sv, '_run', side_effect=capture):
            for full in (True, False):
                sv._solve_candidates(small, costs, full, True, None)
            sv._solve_candidates(random_field(rng, 30, 30), costs, True, True, None)
            for rows, cols in ((5, 25), (14, 16), (10, 10), (4, 15), (3, 40)):
                field = next(f for f in (random_field(rng, rows, cols) for _ in range(20)) if ch.is_solvable(f))
                sv._solve_candidates(field, costs, True, True, None)
            field = random_field(rng, 50, 50)
            for edge in (True, False):
                sv._solve_candidates(field, costs, False, True, None, edge)
            sv._solve_candidates(field, costs, False, True, None, False, True)
            sv._solve_candidates(field, costs, False, True, None, False, True, True)
            sv._solve_candidates(field, costs, False, True, None, False, True, True, True)
            sv._solve_candidates(random_field(rng, 56, 56), costs, False, True, None, False, False, False, True)
        greedy = [('greedy', seed) for seed in range(1, sv.GREEDY_ORDERS + 1)]
        self.assertEqual(plans.pop(), [('rounds', (1, 3136, sv.ROUNDS_SWEEPS, True, sv._auto_spread(3136), auto))
                                       for auto in (sv.ROUNDS_AUTO_MORE, sv.ROUNDS_AUTO)] + greedy)
        beams = [[p for kind, p in plan if kind == 'begin' and p[0] == 'beam'] for plan in plans]
        far = [[kind for kind, _ in plan].count('far') for plan in plans]
        self.assertEqual((len(beams[0]), far[0]), (3 + len(sv.BEAM_FAR_VARIANTS + sv.BEAM_FAR_HUGE_EXTRA), 1))
        # Оба дополнительных метода включаются от 15 клеток, даже если полная сборка не окупается.
        self.assertEqual((len(beams[1]), far[1]), (2, 1))
        self.assertEqual([kind for kind, _ in plans[1]].count('greedy'), sv.GREEDY_ORDERS)
        self.assertEqual(plans[2][-1-len(greedy)], ('rounds', (12, 900, sv.ROUNDS_SWEEPS, True, 0)))
        rounds = [[p for kind, p in plan if kind == 'rounds'] for plan in plans[3:]]
        mid = [[(k, cells, sv.ROUNDS_SWEEPS, False, 0) for k in sv.ROUNDS_MID_SCALES] +
               [(k, cells, sv.ROUNDS_SWEEPS, True, s) for k, s in sv.ROUNDS_MID_SPREAD_RUNS] for cells in (125, 224)]
        edge = [(k, start, sv.ROUNDS_SWEEPS, True, 0) for k, start in sv.ROUNDS_EDGE_RUNS]
        spread = [(k, 2500, sv.ROUNDS_SWEEPS, True, s) for k, s in sv.ROUNDS_SPREAD_RUNS]
        first = [(k, 2500, sv.ROUNDS_SWEEPS, True, s, f)
                 for k, s, f in sv._first_runs(2500) + sv._wide_first_runs(2500)[::-1]]
        auto = [(6, 2500, sv.ROUNDS_SWEEPS, True, 64, a) for a in (sv.ROUNDS_AUTO_MORE, sv.ROUNDS_AUTO)]
        self.assertEqual(rounds, mid + [[]] * 3 + [edge, [], spread, spread + first, spread + first + auto])
        self.assertEqual(plans[-3], [('rounds', p) for p in spread] + greedy)
        self.assertEqual(plans[-2], [('rounds', p) for p in spread + first] + greedy)
        self.assertEqual(plans[-1], [('rounds', p) for p in spread + first + auto] + greedy)
        # В свободном режиме частичный ответ допустим и при геометрическом прогнозе полной сборки.
        by_steps = [('reach', steps) for steps in sv.REACH_STEPS[::-1]]
        self.assertEqual(reach, [[]] * 2 + [by_steps] + [[]] * 5 + [by_steps] * 6)

    def test_first_runs(self):
        """Ширина первого поиска - по размеру области (ROUNDS_FIRST_RUNS): на 58 x 58 луч первого поиска в 5 и 6 раз
        шире обычного, на 70 x 70 - в 7 и 8 раз, spread - ROUNDS_FIRST_ZONES на единицу ширины; одинаковые варианты
        не повторяются (на 50 x 50 оба - в 4 раза), луч не уже обычного; first * клеток не больше ROUNDS_FIRST_WORK
        (на 82 x 82 - в 10 и 11 раз, на 85 x 85 вместо 10 и 12 - только в 10)"""
        zones = sv.ROUNDS_FIRST_ZONES
        for cells, firsts in ((58 * 58, (5, 6)), (70 * 70, (7, 8)), (50 * 50, (4,)), (10, (1,)), (82 * 82, (10, 11)),
                              (85 * 85, (10,))):
            with self.subTest(cells=cells):
                self.assertEqual(sv._first_runs(cells), [(1, zones * f, f) for f in firsts])

    def test_wide_first_runs(self):
        """Первый поиск шире (ROUNDS_WIDE_FIRST_RUNS): first - наибольший, при котором first * клеток не больше
        заданного, но не больше наибольшего (58 x 58 и 70 x 70 - в 16, 14 и 12 раз шире обычного, 75 x 75 - в 14, 12
        и 10); вариант идёт, только если его первый поиск шире, чем у ROUNDS_FIRST_RUNS (на 79 x 79 там в 10 раз -
        третий, в 9 раз, не идёт, на 80 x 80 - в 11 раз: идёт только первый, в 12 раз)"""
        zones = sv.ROUNDS_WIDE_FIRST_ZONES
        for cells, firsts in ((58 * 58, (16, 14, 12)), (70 * 70, (16, 14, 12)), (75 * 75, (14, 12, 10)),
                              (79 * 79, (12, 11)), (80 * 80, (12,))):
            with self.subTest(cells=cells):
                self.assertEqual(sv._wide_first_runs(cells), [(1, zones * f, f) for f in firsts])

    def test_auto_first(self):
        """Первый поиск варианта ROUNDS_AUTO (_auto_first): без предела времени - None (вариант не идёт, пробного
        поиска нет); с пределом через сутки - самая большая начальная ширина (ROUNDS_AUTO_MOST, но луч - до
        BEAM_MAX_WIDTH: на 20 x 20 в 35 раз шире обычного), она же наибольшая, срок через много часов и луч
        остальных поисков, как
        у варианта; с пределом, до которого меньше запаса на доделку, - None. Пробные поиски - с разнообразием
        варианта, на поле меньше ROUNDS_FIRST_MIN_CELLS клеток лучом в ROUNDS_AUTO_MID_GAIN * 6 = 12 раз шире
        обычного (у ROUNDS_SPREAD_RUNS - 6), на 56 x 56 - в ROUNDS_AUTO_GAIN * 16 = 20 раз (у ROUNDS_WIDE_FIRST_RUNS -
        16): такой же поиск на ход, затем по ROUNDS_AUTO_PROBE ходов, пока не пройдёт ROUNDS_AUTO_PROBE_SECONDS
        (хотя бы один)"""
        field, costs = random_field(random.Random(9), 20, 20), np.array([1, 1, 1, 1])
        distance = sv._manhattan(field)
        unit = sv.BEAM_STATES_PER_CELL * field.size // (2 * distance + 10)
        self.assertLess(unit, sv.ROUNDS_MAX_WIDTH)
        self.assertEqual(sv._unit_width(field), unit)
        most = min(sv.ROUNDS_AUTO_MOST, sv.BEAM_MAX_WIDTH // unit)
        self.assertEqual(most, 35)
        calls = []
        beam = sv.beam

        def logged(board, **kwargs):
            calls.append((kwargs['levels'], kwargs['max_width'], kwargs['spread']))
            return beam(board, **kwargs)

        try:
            with mock.patch.object(sv, 'beam', side_effect=logged), mock.patch.object(sv, 'ROUNDS_AUTO_PROBE', 8), \
                    mock.patch.object(sv, 'ROUNDS_AUTO_PROBE_SECONDS', 0):
                self.assertIsNone(sv._auto_first(field, costs, 6, 64))
                self.assertEqual(calls, [])
                sv.deadline = time.monotonic() + 86400
                first, until, top, scale = sv._auto_first(field, costs, 6, 64)
                self.assertEqual((first, top, scale), (most, most, 6))
                self.assertGreater(until, time.monotonic() + 3600)
                probe = (12 * sv.ROUNDS_MAX_WIDTH, 64)
                self.assertEqual(calls, [(1, *probe), (8, *probe)])
                calls.clear()
                with mock.patch.object(sv, 'ROUNDS_AUTO_PROBE_SECONDS', 0.5):
                    self.assertEqual(sv._auto_first(field, costs, 6, 64)[0], most)
                self.assertGreater(len(calls), 2)
                self.assertEqual(set(calls[1:]), {(8, *probe)})
                calls.clear()
                big = random_field(random.Random(9), 56, 56)
                spread = sv._auto_spread(big.size)
                self.assertEqual(sv._auto_first(big, costs, 1, spread)[3], 1)
                probe = (20 * sv.ROUNDS_MAX_WIDTH, spread)
                self.assertEqual(calls, [(1, *probe), (8, *probe)])
                sv.deadline, sv.reserve = time.monotonic() + 1, 10.0
                self.assertIsNone(sv._auto_first(field, costs, 6, 64))
        finally:
            sv.deadline, sv.reserve, sv.interrupted = None, 0.0, False
        self.assertEqual(sv._manhattan(np.array([[2, 1], [3, E]])), 2)
        self.assertEqual(sv._auto_spread(58 * 58), 256)    # у варианта с первым поиском в 16 раз шире

    def test_auto_first_scale(self):
        """На поле меньше ROUNDS_FIRST_MIN_CELLS клеток луч остальных поисков варианта ROUNDS_AUTO - как у варианта
        (ROUNDS_AUTO_MID_REST[1] секунд на ход после первого поиска), если с ним первый поиск успевает стать самым
        широким; иначе - обычный (ROUNDS_AUTO_MID_REST[0]), а если и с ним первый поиск уже least (в 12 раз шире
        обычного), вариант не идёт. Срок первого поиска - чтобы вариант кончился за долю ROUNDS_AUTO_SHARE времени
        до предела"""
        field, costs = random_field(random.Random(9), 20, 20), np.array([1, 1, 1, 1])
        most, moves = 35, sv.ROUNDS_AUTO_MOVES * sv._manhattan(field)
        fast, wide = (rest * moves for rest in sv.ROUNDS_AUTO_MID_REST)     # секунд после первого поиска
        per = moves * sv._unit_width(field) * sv.ROUNDS_AUTO_STATE      # секунд первого поиска на единицу ширины
        try:
            with mock.patch.object(sv, '_probe_state', return_value=sv.ROUNDS_AUTO_STATE):
                for spend, scale, rest in ((wide + 2 * most * per, 6, wide), (wide + most / 2 * per, 1, fast)):
                    sv.deadline = time.monotonic() + spend / sv.ROUNDS_AUTO_SHARE
                    first, until, _, got = sv._auto_first(field, costs, 6, 64)
                    self.assertEqual((first, got), (min(most, int((spend - rest) / per)), scale))
                    self.assertAlmostEqual(until - time.monotonic(), spend - rest, delta=1)
                self.assertLess(first, most)
                sv.deadline = time.monotonic() + (fast + 6 * per) / sv.ROUNDS_AUTO_SHARE
                self.assertIsNone(sv._auto_first(field, costs, 6, 64))
        finally:
            sv.deadline, sv.reserve, sv.interrupted = None, 0.0, False

    def test_auto_first_more(self):
        """Второй раз варианта ROUNDS_AUTO (_auto_first(..., more=True)): пробные поиски - лучом
        в ROUNDS_AUTO_MORE_GAIN раз шире предела первого раза (на 20 x 20 - в 35 раз, так в 53), наибольшая ширина -
        ROUNDS_AUTO_MORE_MOST, но луч - до ROUNDS_AUTO_MORE_WIDTH (там в 114 раз шире обычного); луч остальных
        поисков - как у варианта (в 6 раз шире), если с ним первый поиск успевает хотя бы least, а не most;
        если такой первый поиск не успевает и с обычным лучом остальных поисков - None"""
        field, costs = random_field(random.Random(9), 20, 20), np.array([1, 1, 1, 1])
        unit, moves = sv._unit_width(field), sv.ROUNDS_AUTO_MOVES * sv._manhattan(field)
        least = int(np.ceil(sv.ROUNDS_AUTO_MORE_GAIN * min(sv.ROUNDS_AUTO_MOST, sv.BEAM_MAX_WIDTH // unit)))
        most = min(sv.ROUNDS_AUTO_MORE_MOST, sv.ROUNDS_AUTO_MORE_WIDTH // unit)
        self.assertEqual((least, most), (53, 114))
        per = moves * unit * sv.ROUNDS_AUTO_STATE      # секунд первого поиска на единицу ширины
        try:
            with mock.patch.object(sv, '_probe_state', return_value=sv.ROUNDS_AUTO_STATE) as probe:
                sv.deadline = time.monotonic() + 86400
                first, until, top, scale = sv._auto_first(field, costs, 6, 64, True)
                self.assertEqual((first, top, scale), (most, most, 6))
                probe.assert_called_once_with(field, costs, least, 64)
                sv.deadline = time.monotonic() + (sv.ROUNDS_AUTO_MID_REST[1] * moves + (least + 2) * per) / \
                    sv.ROUNDS_AUTO_SHARE
                first, until, top, scale = sv._auto_first(field, costs, 6, 64, True)
                self.assertEqual((first in (least, least + 1), top, scale), (True, most, 6))
                sv.deadline = time.monotonic() + (sv.ROUNDS_AUTO_MID_REST[0] * moves + (least - 0.5) * per) / \
                    sv.ROUNDS_AUTO_SHARE
                self.assertIsNone(sv._auto_first(field, costs, 6, 64, True))
        finally:
            sv.deadline, sv.reserve, sv.interrupted = None, 0.0, False

    def test_auto_small(self):
        """На поле 12×12 с лимитом времени план включает адаптивный поиск. Поле 11×11 меньше порога."""
        rng = random.Random(1)
        flags = []

        def capture(field, costs, full, rounds, pool, edge=False, spread=False, first=False, auto=False,
                    *, search_costs, long_budget, short_winner):
            np.testing.assert_array_equal(search_costs, costs)
            flags.append((spread, auto))
            return []

        try:
            # Флаги плана уже записаны в capture, последующая доводка пути их не меняет.
            with mock.patch.object(sv, '_solve_candidates', side_effect=capture), \
                 mock.patch.object(sv.endsearch, 'improve_tail', side_effect=lambda f, c, m, *args: m):
                for rows in (12, 11):
                    sv.deadline = time.monotonic() + 1800
                    sv.solve(random_field(rng, rows, rows), np.array([1] * 4))
        finally:
            sv.deadline, sv.reserve, sv.interrupted = None, 0.0, False
        self.assertEqual(flags, [(False, True), (False, False)])

    def test_auto_mid_costs(self):
        """На поле 40×40 набор способов одинаков при ценах 2 и 4. Адаптивная ширина требует лимита времени."""
        field = random_field(random.Random(3), 40, 40)
        flags = []

        def capture(field, costs, full, rounds, pool, edge=False, spread=False, first=False, auto=False,
                    *, search_costs, long_budget, short_winner):
            np.testing.assert_array_equal(search_costs, costs)
            flags.append((spread, auto))
            return []

        try:
            with mock.patch.object(sv, '_solve_candidates', side_effect=capture), \
                 mock.patch.object(sv.endsearch, 'improve_tail', side_effect=lambda f, c, m, *args: m):
                for cost, limit in ((2, 1800), (4, 1800), (2, None)):
                    sv.deadline = None if limit is None else time.monotonic() + limit
                    sv.solve(field, np.array([cost] * 4))
        finally:
            sv.deadline, sv.reserve, sv.interrupted = None, 0.0, False
        self.assertEqual(flags, [(True, True), (True, True), (True, False)])

    def test_auto_variant(self):
        """Вариант ROUNDS_AUTO идёт с шириной, сроком и наибольшей шириной первого поиска и лучом остальных поисков
        из _auto_first (по лучу и spread из плана), а если там None, не идёт: все решения None. Второй раз
        (ROUNDS_AUTO_MORE) - отдельная задача: _auto_first(..., more=True), решений столько же"""
        field, costs = random_field(random.Random(10), 12, 12), np.array([1, 1, 1, 1])
        size = 1 + len(sv.ROUNDS_WINDOWS)
        for marker, more in ((sv.ROUNDS_AUTO, False), (sv.ROUNDS_AUTO_MORE, True)):
            param = (6, 144, 8, True, 64, marker)
            with self.subTest(marker=marker):
                with mock.patch.object(sv, '_auto_first', return_value=None) as auto, \
                        mock.patch.object(sv, 'solve_rounds') as rounds:
                    self.assertEqual(sv._big_variant('rounds', field, costs, param), [None] * size)
                    auto.assert_called_once_with(field, costs, 6, 64, more)
                    rounds.assert_not_called()
                with mock.patch.object(sv, '_auto_first', return_value=(60, 456.0, 112, 1)) as auto, \
                        mock.patch.object(sv, 'solve_rounds', return_value=[None] * size) as rounds:
                    self.assertEqual(sv._big_variant('rounds', field, costs, param), [None] * size)
                    auto.assert_called_once_with(field, costs, 6, 64, more)
                    rounds.assert_called_once_with(field, costs, 144, 1, 8, sv.ROUNDS_WINDOWS, True, 64, 60, 456.0, 112)

    def test_rounds_until(self):
        """Поиски по очереди со сроком первого поиска (until): первый поиск - со сроком, начальной шириной first
        и наибольшей widest (по умолчанию ROUNDS_AUTO_MOST, луч - до BEAM_MAX_WIDTH; first не меньше неё - сразу вся
        ширина луча, math.inf), остальные - без срока; срок прошёл (ширина пересчитывается после каждой пачки ходов) -
        ходы те же, что у варианта с обычным лучом"""
        field, costs = random_field(random.Random(11), 12, 12), np.array([1, 1, 1, 1])
        unit = sv._unit_width(field)
        most = min(sv.ROUNDS_AUTO_MOST, sv.BEAM_MAX_WIDTH // unit)
        calls = []
        beam = sv.beam

        def logged(board, **kwargs):
            calls.append((kwargs['max_width'], kwargs['until']))
            return beam(board, **kwargs)

        with mock.patch.object(sv, 'beam', side_effect=logged), mock.patch.object(sv, 'BEAM_ADAPT_SECONDS', 0.0):
            past = sv.solve_rounds(field, costs, field.size, 1, 0, (), True, 16, 5, 0.0)
            first = calls[0]
            calls.clear()
            wide = sv.solve_rounds(field, costs, field.size, 1, 0, (), True, 16, 5, 0.0, 3 * most)
            second = calls[0]
            calls.clear()
            top = sv.solve_rounds(field, costs, field.size, 1, 0, (), True, 16, most, 0.0)
        self.assertEqual(first, (most * sv.ROUNDS_MAX_WIDTH, (0.0, 5 * unit, unit)))
        self.assertEqual(second, (3 * most * sv.ROUNDS_MAX_WIDTH, (0.0, 5 * unit, unit)))
        self.assertEqual(calls[0], (most * sv.ROUNDS_MAX_WIDTH, (0.0, math.inf, unit)))
        self.assertEqual({u for _, u in calls[1:]}, {None})
        self.assertEqual(past, sv.solve_rounds(field, costs, field.size, 1, 0, (), True, 16))
        self.assertEqual(wide, past)
        self.assertEqual(top, past)

    def test_method_name(self):
        """Названия способов для вывода (answer_method): у поисков по очереди - ширина луча, разнообразие или
        область, с которой начинаются поиски, возврат свободной клетки и окна на поздней стадии (номер решения
        варианта), у жадной установки - номер порядка"""
        rounds, spread = 'Лучевой поиск со сборкой линий', 'Лучевой поиск со сборкой линий (отбор по зонам)'
        for step, index, want in (
                ((rounds, 'rounds', (1, 625, 0, False, 0)), 0, f'{rounds} (обычный луч, с области до 625 клеток)'),
                ((rounds, 'rounds', (12, 900, 8, True, 0)), 2,
                 f'{rounds} (луч в 12 раз шире, с области до 900 клеток, возврат клетки к середине беспорядка, '
                 f'окна до {sv.ROUNDS_WINDOWS[1][0]} линий)'),
                ((rounds, 'rounds', (3, 625, 8, False, 0)), 1, f'{rounds} (луч в 3 раза шире, с области до 625 клеток, '
                 f'возврат клетки к первой фишке не на месте, окна до {sv.ROUNDS_WINDOWS[0][0]} линий)'),
                ((spread, 'rounds', (6, 2500, 8, True, 64)), 0, f'{spread} (луч в 6 раз шире, разнообразие 64)'),
                ((spread, 'rounds', (1, 2500, 8, True, 64, 24)), 2, f'{spread} (обычный луч, первый поиск в 24 раза '
                 f'шире, разнообразие 64, окна до {sv.ROUNDS_WINDOWS[1][0]} линий)'),
                ((spread, 'rounds', (1, 7396, 8, True, 320, sv.ROUNDS_AUTO)), 0, f'{spread} (обычный луч, первый поиск '
                 f'шире - по скорости компьютера, разнообразие 320)'),
                ((spread, 'rounds', (6, 2500, 8, True, 64, sv.ROUNDS_AUTO)), 3, f'{spread} (луч в 6 раз шире '
                 f'или обычный, первый поиск шире - по скорости компьютера, разнообразие 64, окна до '
                 f'{sv.ROUNDS_WINDOWS[2][0]} линий)'),
                ((spread, 'rounds', (6, 2500, 8, True, 64, sv.ROUNDS_AUTO_MORE)), 2,
                 f'{spread} (луч в 6 раз шире или обычный, первый поиск шире - по скорости компьютера, второй раз, '
                 f'ещё шире, разнообразие 64, окна до {sv.ROUNDS_WINDOWS[1][0]} линий)'),
                ((spread, 'rounds', (6, 2500, 8, True, 64, sv.ROUNDS_AUTO_MORE)), 0,
                 f'{spread} (луч в 6 раз шире или обычный, первый поиск шире - по скорости компьютера, второй раз, '
                 f'ещё шире, разнообразие 64)'),
                ((spread, 'rounds', (1, 2500, 8, True, 64, 256, True)), 0, f'{spread} (обычный луч, первый поиск '
                 f'в 256 раз шире на видеокарте, разнообразие 64)'),
                (('Жадная установка фишек в другом порядке', 'greedy', 5), 0,
                 'Жадная установка фишек в другом порядке (порядок 5)'),
                (('Лучевой поиск', 'begin', ('beam', {})), 0, 'Лучевой поиск')):
            with self.subTest(want=want):
                self.assertEqual(sv._method_name(*step, index), want)

    @staticmethod
    def large_plan(field, *, force=True, parallel=True, seconds=1800, gpu=True, all_methods=False, prices=(1, 1, 1, 1),
                   full=True):
        """Возвращает штатные кортежи плана для заданных поля, цен, режима, срока, наличия GPU и признака full."""
        costs = np.array(prices, dtype=int)
        with mock.patch.multiple(sv, _force=force, all_methods=all_methods), \
                mock.patch.object(sv, '_time_left', return_value=seconds), \
                mock.patch.object(sv, 'gpu_ready', return_value=gpu), \
                mock.patch.object(sv, '_run', return_value=[]) as execute:
            sv._solve_candidates(field, costs, full, True, object() if parallel else None, spread=True,
                                 first=field.size >= sv.ROUNDS_FIRST_MIN_CELLS, auto=seconds is not None)
        return [args for _, _, args in execute.call_args.args[2]]

    def test_force_gpu_mid_plan(self):
        """На перемешанном среднем поле долгий параллельный -f допускает два последовательных широких поиска GPU."""
        rng = random.Random(81108)
        for rows, cols, eligible in ((48, 48, True), (51, 52, True), (47, 53, False), (16, 150, False)):
            field = next(f for f in (random_field(rng, rows, cols) for _ in range(20)) if ch.is_solvable(f))
            cpu = self.large_plan(field, gpu=False)
            extra = []
            if eligible:
                runs = sv._first_runs(field.size) + sv._wide_first_runs(field.size)
                k, spread, first = max(runs, key=lambda r: (r[1], r[2]))
                extra = [('rounds', (k, field.size, sv.ROUNDS_SWEEPS, True, spread, first*sv.GPU_FIRST_SCALE, True))]
                other = min((z for _, z, _ in runs if 0 < z < spread), key=lambda z: abs(2*z - spread))
                args = extra[0][1]
                extra.append(('rounds', (*args[:4], other, *args[5:])))
            with self.subTest(shape=field.shape):
                self.assertEqual(self.large_plan(field), cpu + extra)
            if eligible:
                for options in ({'force': False}, {'parallel': False}, {'seconds': 900}, {'seconds': None}):
                    with self.subTest(options=options):
                        gpu_plan = [t for t in self.large_plan(field, **options) if t[0] != 'reach_gpu']
                        self.assertEqual(gpu_plan, self.large_plan(field, gpu=False, **options))
        near = scrambled_field(rng, 48, 50, 30)
        self.assertEqual(self.large_plan(near), self.large_plan(near, gpu=False))

    def test_force_gpu_below_48_plan(self):
        """На плотном поле меньше 48 x 48 долгий параллельный -f добавляет широкие поиски на видеокарте: до 25 x 25
        клеток два по очереди и второй идёт и без работы CPU (pair_always), дальше один шире. И те, и другой - вместо
        варианта по скорости (оба раза). Остальной план прежний. Для CUDA и OpenCL план одинаков."""
        rng = random.Random(291126)
        k, spread = max(sv.ROUNDS_SPREAD_RUNS)
        for rows, cols in ((12, 12), (20, 20), (12, 40), (25, 25), (25, 26), (30, 30), (40, 40), (47, 49)):
            field = next(f for f in (random_field(rng, rows, cols) for _ in range(20)) if ch.is_solvable(f))
            unit = sv._unit_width(field)
            # Чем больше ходов в первом поиске, тем уже луч: обе реализации должны успеть без подстройки к сроку
            wide = min(sv.GPU_MID_WIDE_WIDTH, int(sv.GPU_MID_WORK / (sv.ROUNDS_AUTO_MOVES * sv._manhattan(field))))
            self.assertGreater(wide, sv.GPU_MID_WIDTH)
            expected = [(spread, wide)]
            if field.size <= 25 * 25:
                expected = [(spread, sv.GPU_MID_WIDTH), (sv.GPU_MID_SPREAD, wide)]
            for prices in ((1, 1, 1, 1), (0, 6, 1, 3), (0, 0, 0, 0)):
                with self.subTest(shape=field.shape, prices=prices):
                    cpu = self.large_plan(field, gpu=False, prices=prices)
                    with mock.patch.object(sv, '_run_candidate_plan', wraps=sv._run_candidate_plan) as execute:
                        plan = self.large_plan(field, prices=prices)
                        with mock.patch.object(sv, 'opencl_device', '0:0'):
                            self.assertEqual(self.large_plan(field, prices=prices), plan)
                    kept = [t for t in cpu if not (t[0] == 'rounds' and t[1][5:6] in ((sv.ROUNDS_AUTO,), (sv.ROUNDS_AUTO_MORE,)))]
                    self.assertEqual(len(cpu) - len(kept), 2)
                    cpu = kept
                    pair = (len(cpu), len(cpu) + 1) if len(expected) == 2 else None
                    self.assertEqual([call.args[5] for call in execute.call_args_list], [pair] * 2)
                    self.assertEqual([call.kwargs.get('pair_always', False) for call in execute.call_args_list],
                                     [pair is not None] * 2)
                    self.assertEqual(plan[:len(cpu)], cpu)
                    for (kind, param), (zones, width) in zip(plan[len(cpu):], expected, strict=True):
                        self.assertEqual((kind, param[:5], param[6:]),
                                         ('rounds', (k, field.size, sv.ROUNDS_SWEEPS, True, zones), (True,)))
                        self.assertLessEqual(param[5] * unit, width)
                        self.assertGreater((param[5] + 1) * unit, width)
        # без -f - в test_normal_gpu_mid_plan: там, где полная сборка окупается, эти поиски идут и в обычном режиме
        for options in ({'parallel': False}, {'seconds': 900}, {'seconds': None}):
            with self.subTest(options=options):
                gpu_plan = [t for t in self.large_plan(field, **options) if t[0] != 'reach_gpu']
                self.assertEqual(gpu_plan, self.large_plan(field, gpu=False, **options))
        near = scrambled_field(rng, 30, 30, 30)
        half = scrambled_field(rng, 20, 20, 0)
        half[:8] = half[:8, ::-1].copy()
        self.assertFalse(sv.nearly_solved(half))
        for local in (near, half):      # близкое к цели и наполовину собранное поле
            self.assertEqual(self.large_plan(local), self.large_plan(local, gpu=False))

    def test_normal_gpu_mid_plan(self):
        """В обычном режиме на плотном поле, где полная сборка окупается, при пуле и сроке больше 15 минут идут те же
        широкие поиски на видеокарте, что и с -f (до 25 x 25 - пара, дальше один), вместо варианта по скорости.
        Остальной план прежний, только поиска по близким фишкам на процессоре на полях до REACH_CPU_GPU_MAX_CELLS
        клеток нет. От REACH_MIN_CELLS клеток - только если полная сборка окупается и в ценах из файла
        (_full_pays), иначе на видеокарте остаётся поиск по близким фишкам."""
        rng = random.Random(21226)

        def gpu_side(field, cpu_plan):
            """План без видеокарты, каким он остаётся с ней: без reach на процессоре до REACH_CPU_GPU_MAX_CELLS"""
            if field.size > sv.REACH_CPU_GPU_MAX_CELLS:
                return cpu_plan
            return [t for t in cpu_plan if t[0] != 'reach']

        for rows, cols in ((12, 12), (15, 15), (12, 19), (19, 21), (20, 20), (30, 30), (40, 40)):
            field = next(f for f in (random_field(rng, rows, cols) for _ in range(20)) if ch.is_solvable(f))
            for prices in ((1, 1, 1, 1), (0, 6, 1, 3), (3, 7, 11, 2)):
                with self.subTest(shape=field.shape, prices=prices):
                    cpu = self.large_plan(field, force=False, gpu=False, prices=prices)
                    with mock.patch.object(sv, '_run_candidate_plan', wraps=sv._run_candidate_plan) as execute:
                        plan = self.large_plan(field, force=False, prices=prices)
                    pair = execute.call_args.args[5]
                    if field.size >= sv.REACH_MIN_CELLS and not sv._full_pays(field, np.array(prices)):
                        self.assertIsNone(pair)
                        self.assertEqual([t for t in plan if t not in cpu], [('reach_gpu', max(sv.REACH_STEPS))])
                        continue
                    forced = [t for t in self.large_plan(field, prices=prices) if t[0] == 'rounds' and t[1][-1] is True]
                    auto = [t for t in cpu if t[0] == 'rounds' and t[1][5:6] in ((sv.ROUNDS_AUTO,), (sv.ROUNDS_AUTO_MORE,))]
                    self.assertEqual(len(auto), 2)
                    self.assertEqual([t for t in plan if t not in cpu], forced)
                    self.assertEqual([t for t in plan if t not in forced],
                                     [t for t in gpu_side(field, cpu) if t not in auto])
                    if field.size > sv.GPU_MID_PAIR_MAX_CELLS:
                        self.assertEqual(len(forced), 1)
                        self.assertIsNone(pair)
                        self.assertFalse(execute.call_args.kwargs.get('pair_always', False))
                    else:
                        self.assertEqual(len(forced), 2)
                        self.assertIsNotNone(pair)
                        self.assertEqual([plan[k] for k in pair], forced)
                        self.assertIs(execute.call_args.kwargs.get('pair_always'), True)
                    # без пула, долгого срока или full поисков GPU_MID нет (от REACH_MIN_CELLS клеток - reach_gpu)
                    for options in ({'parallel': False}, {'seconds': 900}, {'seconds': None}, {'full': False}):
                        self.assertEqual([t for t in self.large_plan(field, force=False, prices=prices, **options)
                                          if t[0] != 'reach_gpu'],
                                         gpu_side(field, self.large_plan(field, force=False, gpu=False,
                                                                         prices=prices, **options)))

    def test_widest_mid_beam_fits_one_opencl_buffer(self):
        """Таблица бывших расположений самого широкого луча занимает 2 ГиБ: 4 ГиБ не поместились бы в буфер."""
        bits = 16
        while (1 << bits) * sv._CodeSet.LOAD < (sv.BEAM_SEEN_GENERATION + 1) * sv.GPU_MID_WIDE_WIDTH:
            bits += 1
        self.assertEqual(2 * 8 << bits, 2 * 1024**3)

    def test_force_plain_rounds_by_field(self):
        """Обычные лучи сохраняются на узких и компактных локальных полях независимо от цен."""
        rng = random.Random(67)
        near = scrambled_field(random.Random(42), 20, 20, 1000)
        self.assertTrue(sv.nearly_solved(near))
        self.assertLess(2 * ch.count_placed(near), near.size - 1)
        partial = scrambled_field(rng, 20, 20, 0)
        partial[:8] = partial[:8, ::-1].copy()
        self.assertFalse(sv.nearly_solved(partial))
        self.assertGreater(2 * ch.count_placed(partial), partial.size - 1)
        for field, skip in ((near, False), (partial, False), (random_field(rng, 19, 32), False),
                            (random_field(rng, 20, 20), True), (scrambled_field(rng, 47, 50, 24), False),
                            (scrambled_field(rng, 48, 50, 24), True), (random_field(rng, 51, 52), True),
                            (random_field(rng, 90, 90), True), (random_field(rng, 100, 100), True)):
            for prices in ((1, 1, 1, 1), (0, 6, 1, 3), (0, 0, 0, 0)):
                with self.subTest(shape=field.shape, prices=prices):
                    base = self.large_plan(field, gpu=False, prices=prices, seconds=900)
                    retained = [t for t in base if t[0] != 'rounds' or t[1][4] != 0]
                    self.assertLess(len(retained), len(base))
                    self.assertEqual(self.large_plan(field, gpu=False, prices=prices), retained if skip else base)

    def test_plain_rounds_scope(self):
        """Отсечка касается только обычных лучей в долгом параллельном плане принудительной сборки."""
        field = scrambled_field(random.Random(42), 48, 50, 24)
        for options in ({'parallel': False}, {'force': False}, {'all_methods': True}, {'seconds': 900}, {'seconds': None}):
            with self.subTest(options=options):
                plan = self.large_plan(field, **options)
                self.assertTrue(any(kind == 'rounds' and param[4] == 0 for kind, param in plan))
        for gpu in (True, False):
            self.assertFalse(any(kind == 'rounds' and param[4] == 0 for kind, param in self.large_plan(field, gpu=gpu)))

    def test_gpu_plan(self):
        """С видеокартой (gpu_ready) в плане есть ещё вариант с самым широким из первых поисков - на видеокарте
        в GPU_FIRST_SCALE раз шире, в конце плана перед жадными установками (начинается первым); без неё его нет.
        Где из таких вариантов идёт только вариант по скорости (auto), он тоже есть - со всего поля; на полях больше
        ROUNDS_FIRST_MAX_CELLS (88 x 88) он со всего поля и рядом с первыми поисками, которые идут с области
        ROUNDS_FIRST_MAX_CELLS клеток; где не идут ни те, ни другие, его нет.
        Ошибка видеокарты в этом варианте - без его решения (остальные способы идут), в других вариантах - ошибка"""
        rng = random.Random(8)
        costs = np.array([1, 1, 1, 1])
        field = random_field(rng, 50, 50)
        plans = []

        reach = []      # варианты 'reach' - отдельно (test_reach_plan), в plans - без них

        def capture(field, costs, tasks, pool=None, on_result=None):
            plans.append([args for _, _, args in tasks if args[0] != 'reach'])
            reach.append([args for _, _, args in tasks if args[0] == 'reach'])
            return [[None] for _ in tasks]

        for ready in (False, True):
            with mock.patch.object(sv, '_run', side_effect=capture), mock.patch.object(sv, 'gpu_ready', lambda: ready):
                sv._solve_candidates(field, costs, False, True, None, False, True, True)
        runs = sv._first_runs(2500) + sv._wide_first_runs(2500)[::-1]
        k, s, f = max(runs, key=lambda r: r[2])
        gpu = ('rounds', (k, 2500, sv.ROUNDS_SWEEPS, True, s, f * sv.GPU_FIRST_SCALE, True))
        greedy = len(range(1, sv.GREEDY_ORDERS + 1))
        self.assertEqual(plans[1][:-greedy], plans[0][:-greedy] + [gpu])
        self.assertEqual(plans[1][-greedy:], plans[0][-greedy:])
        big = random_field(rng, 88, 88)
        for first, auto in ((True, False), (False, True), (False, False)):
            del plans[:]
            for ready in (False, True):
                with mock.patch.object(sv, '_run', side_effect=capture), \
                        mock.patch.object(sv, 'gpu_ready', lambda: ready):
                    sv._solve_candidates(big, costs, False, True, None, False, True, first, auto)
            with self.subTest(first=first, auto=auto):
                if not (first or auto):     # видеокарта свободна - на ней поиск по близким фишкам
                    self.assertEqual([p for p in plans[1] if p not in plans[0]], [('reach_gpu', max(sv.REACH_STEPS))])
                    continue
                start = big.size
                # со всего поля - с самым большим разнообразием, и при первых поисках с области 86 x 86
                k, s, f = max(sv._first_runs(start) + sv._wide_first_runs(start), key=lambda r: (r[1], r[2]))
                if first:   # первые поиски на процессоре - по-прежнему с области ROUNDS_FIRST_MAX_CELLS клеток
                    self.assertTrue(any(p[0] == 'rounds' and p[1][1] == sv.ROUNDS_FIRST_MAX_CELLS
                                        and len(p[1]) == 6 for p in plans[1]))
                added = [p for p in plans[1] if p not in plans[0]]
                # больше ROUNDS_FIRST_MAX_CELLS - в GPU_BIG_FIRST_SCALE раз шире (на 50 x 50 выше - GPU_FIRST_SCALE)
                self.assertEqual(added, [('rounds', (k, start, sv.ROUNDS_SWEEPS, True, s, f * sv.GPU_BIG_FIRST_SCALE,
                                                      True))])

        # близкое к сборке поле: луч вчетверо шире занял бы больше GPU_BIG_WIDE_BYTES - вдвое шире, как раньше
        near = np.arange(1, big.size + 1).reshape(big.shape)
        near[-1, -1] = sv.EMPTY
        near[-1, -2:] = near[-1, -2:][::-1]
        near[-2:, -2] = near[-2:, -2][::-1]
        k, s, f = max(sv._first_runs(near.size) + sv._wide_first_runs(near.size), key=lambda r: (r[1], r[2]))
        self.assertEqual(sv._gpu_big_scale(big, f, s), sv.GPU_BIG_FIRST_SCALE)
        self.assertEqual(sv._gpu_big_scale(near, f, s), sv.GPU_BIG_FIRST_SCALE // 2)
        width = f * sv.GPU_BIG_FIRST_SCALE * sv._unit_width(near)
        zones = -(-near.shape[0] // sv.BEAM_ZONE) * -(-near.shape[1] // sv.BEAM_ZONE)
        self.assertGreater(sv.gpu_beam_bytes(near.size, *near.shape, width, zones), sv.GPU_BIG_WIDE_BYTES)

        # больше GPU_WIDE_MIN_CELLS (80 x 80) - тоже по _gpu_big_scale, шире прежнего; 70 x 70 - GPU_FIRST_SCALE
        for side in (70, 80):
            board = random_field(rng, side, side)
            del plans[:]
            for ready in (False, True):
                with mock.patch.object(sv, '_run', side_effect=capture), \
                        mock.patch.object(sv, 'gpu_ready', lambda: ready):
                    sv._solve_candidates(board, costs, False, True, None, False, True, True)
            k, s, f = max(sv._first_runs(board.size) + sv._wide_first_runs(board.size)[::-1], key=lambda r: r[2])
            scale = sv._gpu_big_scale(board, f, s) if side == 80 else sv.GPU_FIRST_SCALE
            with self.subTest(side=side):
                self.assertEqual([p for p in plans[1] if p not in plans[0]],
                                 [('rounds', (k, board.size, sv.ROUNDS_SWEEPS, True, s, f * scale, True))])
                self.assertEqual(scale > sv.GPU_FIRST_SCALE, side == 80)
        # близкое к сборке 80 x 80: даже прежний луч больше GPU_BIG_WIDE_BYTES - как без правила, не уже
        near = np.arange(1, 80 * 80 + 1).reshape(80, 80)
        near[-1, -1] = sv.EMPTY
        near[-1, -2:] = near[-1, -2:][::-1]
        k, s, f = max(sv._first_runs(near.size) + sv._wide_first_runs(near.size), key=lambda r: r[2])
        self.assertEqual(sv._gpu_big_scale(near, f, s), sv.GPU_FIRST_SCALE)

        # меньше ROUNDS_FIRST_MIN_CELLS: вариант по скорости есть, поисков по очереди на видеокарте нет
        mid = random_field(rng, 30, 30)
        del plans[:]
        for ready in (False, True):
            with mock.patch.object(sv, '_run', side_effect=capture), mock.patch.object(sv, 'gpu_ready', lambda: ready):
                sv._solve_candidates(mid, costs, False, True, None, False, True, False, True)
        self.assertEqual([p for p in plans[1] if p not in plans[0]], [('reach_gpu', max(sv.REACH_STEPS))])
        self.assertTrue(any(p[1][-1] == sv.ROUNDS_AUTO for p in plans[0] if p[0] == 'rounds'))

        def fail(*args, **kw):
            raise MemoryError('нет памяти')

        # Работник CUDA не ведёт журнал хода решения: отказ видеокарты идёт в stderr, а её память освобождается
        errors = io.StringIO()
        with mock.patch.object(sv, 'solve_rounds', fail), mock.patch.object(sv, 'progress', None), \
                mock.patch.object(sv, '_release_gpu') as release, redirect_stderr(errors):
            self.assertEqual(sv._big_variant('rounds', field, costs, gpu[1]), [None] * (1 + len(sv.ROUNDS_WINDOWS)))
            release.assert_called_once_with()
            with self.assertRaises(MemoryError):
                sv._big_variant('rounds', field, costs, gpu[1][:-1])
            release.assert_called_once_with()
        self.assertEqual(errors.getvalue(),
                         f'\n{ud.WARN_LOG_KW} CUDA: Видеокарта: MemoryError: нет памяти{Fore.RESET}\n')

        # с пределом времени луч первого поиска на видеокарте - к сроку (_gpu_until): самый широкий - тот же
        calls = []

        def capture_rounds(*args, **kw):
            calls.append((args, kw))
            return [None] * (1 + len(sv.ROUNDS_WINDOWS))

        with mock.patch.object(sv, 'solve_rounds', capture_rounds), \
                mock.patch.object(sv, '_probe_state', side_effect=AssertionError('без пробного поиска')):
            sv._big_variant('rounds', field, costs, gpu[1])
            with mock.patch.object(sv, 'deadline', time.monotonic() + 600):
                sv._big_variant('rounds', field, costs, gpu[1])
                until = sv._gpu_until(field)
        widest = gpu[1][5]
        self.assertEqual(calls[0][1], dict(until=None, widest=widest, gpu=True))
        self.assertEqual(calls[1][1]['widest'], widest)
        self.assertTrue(calls[1][1]['gpu'])
        self.assertLess(time.monotonic(), calls[1][1]['until'])
        self.assertLess(abs(calls[1][1]['until'] - until), 5)

    def test_reach_cpu_with_gpu(self):
        """Поиск по близким фишкам на процессоре при работающей видеокарте (REACH_CPU_GPU_MAX_CELLS): без -f на поле
        30 x 30 его нет, на 88 x 88 - есть, с -f на 88 x 88 - нет; без видеокарты он везде, где шёл"""
        rng = random.Random(9)
        costs = np.array([1, 1, 1, 1])
        reach = []

        def capture(field, costs, tasks, pool=None, on_result=None):
            reach.append([args for _, _, args in tasks if args[0] == 'reach'])
            return [[None] for _ in tasks]

        by_steps = [('reach', steps) for steps in sv.REACH_STEPS[::-1]]
        mid, big = random_field(rng, 30, 30), random_field(rng, 88, 88)
        for ready in (False, True):
            for field, force, kept in ((mid, False, not ready), (big, False, True), (big, True, not ready)):
                del reach[:]
                with self.subTest(ready=ready, cells=field.size, force=force), \
                        mock.patch.object(sv, '_run', side_effect=capture), \
                        mock.patch.object(sv, 'gpu_ready', lambda: ready), mock.patch.object(sv, '_force', force):
                    sv._solve_candidates(field, costs, force, True, None)
                    self.assertEqual([r for r in reach if r], [by_steps] if kept else [])

    def test_gpu_reach(self):
        """Поиск по близким фишкам на видеокарте: название, а ошибка видеокарты - без его решений"""
        self.assertEqual(sv._method_name('Лучевой поиск по близким фишкам', 'reach_gpu', 36, 1),
                         'Лучевой поиск по близким фишкам (до 36 шагов, на видеокарте, остаток - жадной установкой)')
        field, costs = random_field(random.Random(4), 20, 20), np.array([1, 1, 1, 1])

        def fail(*args, **kw):
            raise MemoryError('нет памяти')

        reports = []
        with mock.patch.object(sv, 'beam', fail), mock.patch.object(sv, 'progress', lambda *args: reports.append(args)), \
                mock.patch.object(sv, '_release_gpu') as release:
            self.assertEqual(sv._reach_beam(field, costs, 36, gpu=True), [None, None])
            release.assert_called_once_with()
            with self.assertRaises(MemoryError):
                sv._reach_beam(field, costs, 36)
            release.assert_called_once_with()
        # В основном процессе с журналом хода решения отказ видеокарты остаётся в журнале
        self.assertIn((f'{ud.WARN_LOG_KW} Видеокарта: MemoryError: нет памяти{Fore.RESET}', True), reports)

    def test_release_gpu_returns_cached_memory(self):
        """После ошибки видеокарты кэш памяти выбранной реализации луча отдаётся драйверу; без видеокарты - ничего."""
        backend = mock.Mock()
        backend.release.return_value = []
        errors = io.StringIO()
        with mock.patch.object(sv, 'gpu_backend', return_value=backend), redirect_stderr(errors):
            sv._release_gpu()
            backend.release.assert_called_once_with()
            # Отказы драйвера при освобождении - одна строка в stderr, а не трассировка на каждый блок
            backend.release.return_value = [RuntimeError('out of memory')] * 3
            sv._release_gpu()
        self.assertEqual(errors.getvalue(), f'\n{ud.WARN_LOG_KW} Видеокарта: после ошибки драйвер не освободил блоков '
                                            f'памяти: 3 (RuntimeError: out of memory){Fore.RESET}\n')
        with mock.patch.object(sv, 'gpu_backend', return_value=None):
            sv._release_gpu()
        gpu = sv.gpubeam
        if gpu is None or gpu.SIM or not gpu.available():
            self.skipTest('нет видеокарты CUDA с CuPy')
        pool = gpu.xp.get_default_memory_pool()
        data = gpu.xp.zeros(1 << 20, np.uint8)
        del data
        self.assertGreaterEqual(pool.free_bytes(), 1 << 20)     # освобождённый блок остался в кэше CuPy
        self.assertEqual(gpu.release(), [])
        self.assertEqual(pool.free_bytes(), 0)

    def test_task_returns_gpu_memory(self):
        """Задача пула в процессе, загрузившем gpubeam, отдаёт кэш видеопамяти драйверу и после успеха: иначе второй
        вариант пары GPU в другом процессе занимает память сверху. Процесс без gpubeam и OpenCL не освобождают."""
        field, costs = random_field(random.Random(5), 3, 3), np.array([1, 1, 1, 1])

        def func(f, c, extra):
            return extra

        for loaded, device, calls in ((mock.Mock(), None, 1), (None, None, 0), (mock.Mock(), '0:0', 0)):
            with self.subTest(loaded=loaded is not None, device=device), \
                    mock.patch.multiple(sv, gpubeam=loaded, opencl_device=device, deadline=None, reserve=0.0,
                                        interrupted=False), \
                    mock.patch.object(sv, '_release_gpu') as release:
                self.assertEqual(sv._task(None, 0.0, 0.0, func, field, costs, 'путь'), ('путь', False))
                self.assertEqual(release.call_count, calls)

    def test_import_keeps_gpu_and_blas_out(self):
        """import solver не загружает gpubeam (CuPy, numba.cuda): их грузит первая задача на видеокарте или обращение
        к solver.gpubeam. main.py и solver ставят один поток OpenBLAS, не меняя значение пользователя."""
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        code = ('import os, sys; import solver; '
                'before = [m in sys.modules for m in ("gpubeam", "cupy", "numba.cuda")]; '
                'g = solver.gpubeam; import main; '
                'print(*before, g is sys.modules.get("gpubeam"), os.environ["OPENBLAS_NUM_THREADS"])')
        env = {k: v for k, v in os.environ.items() if k != 'OPENBLAS_NUM_THREADS'}
        for value, expected in ((None, '1'), ('4', '4')):
            run_env = dict(env, PYTHONWARNINGS='ignore', **({} if value is None else {'OPENBLAS_NUM_THREADS': value}))
            out = subprocess.run([sys.executable, '-c', code], cwd=root, env=run_env, capture_output=True, text=True,
                                 timeout=300)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertEqual(out.stdout.split(), ['False', 'False', 'False', 'True', expected])

    def test_gpubeam_limits_memory_pool(self):
        """Кэш CuPy ограничен всей памятью видеокарты (а не свободной), один раз в процессе."""
        gpu = sv.gpubeam
        if gpu is None:
            self.skipTest('нет модуля луча CUDA')
        total = 16 * 1024**3
        fake = mock.Mock()
        fake.cuda.Device.return_value.mem_info = (total // 2, total)
        pool = fake.get_default_memory_pool.return_value
        with mock.patch.object(gpu, 'xp', fake), mock.patch.object(gpu, '_limited', False), \
                mock.patch.object(gpu, 'SIM', False):
            gpu._limit_memory()
            gpu._limit_memory()
        pool.set_limit.assert_called_once_with(size=total)

    def test_gpubeam_release_collects_free_errors(self):
        """Ошибки освобождения из деструкторов CuPy не печатаются, а возвращаются списком; обработчики sys
        после освобождения прежние."""
        gpu = sv.gpubeam
        if gpu is None:
            self.skipTest('нет модуля луча CUDA')

        class Block:
            """Блок, драйвер отказывает в его освобождении (как деструктор Python PinnedMemory.__del__)."""

            def __del__(self):
                raise RuntimeError('cudaErrorMemoryAllocation: out of memory')

        class Pool:
            """Кэш CuPy, у которого освобождение блоков кончается ошибками деструкторов."""

            def free_all_blocks(self):
                # Деструктор Cython сначала печатает ошибку через sys.excepthook (PyErr_PrintEx)
                error = RuntimeError('cudaErrorMemoryAllocation: out of memory')
                sys.excepthook(RuntimeError, error, None)
                block = Block()
                del block

        hooks = sys.excepthook, sys.unraisablehook
        fake = mock.Mock(get_default_memory_pool=Pool, get_default_pinned_memory_pool=Pool)
        errors = io.StringIO()
        with mock.patch.object(gpu, 'xp', fake), redirect_stderr(errors):
            failures = gpu.release()
        self.assertEqual(len(failures), 2)
        self.assertTrue(all('out of memory' in str(failure) for failure in failures))
        self.assertEqual(errors.getvalue(), '')
        self.assertEqual((sys.excepthook, sys.unraisablehook), hooks)

    def test_pool_broken_only_for_failed_process_pool(self):
        """Заменять нужно только отказавший ProcessPoolExecutor, а не подставной пул тестов."""
        self.assertFalse(sv._pool_broken(None))
        self.assertFalse(sv._pool_broken(mock.Mock()))
        pool = sv.ProcessPoolExecutor(1, multiprocessing.get_context('spawn'))
        self.addCleanup(pool.shutdown)
        self.assertFalse(sv._pool_broken(pool))
        pool._broken = 'Процесс завершился аварийно'
        self.assertTrue(sv._pool_broken(pool))

    def test_geometric_rounds_modes(self):
        """Прогнозы пороговых вариантов используют шаги фишек и учитывают достижимое число мест."""
        field = random_field(random.Random(6), 60, 60)
        distance = 100_000
        edge = int(sv.ROUNDS_EDGE_RATIO * distance) - sv.ROUNDS_EDGE_GAIN
        spread = int(sv.ROUNDS_SPREAD_RATIO * distance)
        first = int(sv.ROUNDS_FIRST_RATIO * distance)
        auto = int(sv.ROUNDS_AUTO_RATIO * distance)
        for gain, expected in ((edge, (False, False, True, True, True)), (edge + 1, (False, True, True, True, True)),
                               (spread, (False, False, False, True, True)), (first, (False, False, False, False, True)),
                               (auto, (False, False, False, False, False))):
            with self.subTest(gain=gain), mock.patch.object(sv, 'full_solve_bounds', return_value=(distance, gain)) as bounds:
                self.assertEqual(sv._plan_modes(field, True, True, False, True), expected)
                bounds.assert_called_once_with(field, sv.UNIT_COSTS)
        with mock.patch.object(sv, 'full_solve_bounds', return_value=(distance, auto + 1)):
            self.assertFalse(sv._plan_modes(field, False, True, False, True)[4])
            self.assertFalse(sv._plan_modes(field, True, True, False, False)[4])
            self.assertEqual(sv._plan_modes(field, True, False, True, False), (True, False, False, False, False))
        # больше 92 x 92 вариант по скорости идёт только с -f, до 100 x 100 включительно
        for rows, cols, forced in ((92, 92, True), (93, 93, True), (100, 100, True), (100, 101, False)):
            big = random_field(random.Random(7), rows, cols)
            with self.subTest(shape=(rows, cols)),                     mock.patch.object(sv, 'full_solve_bounds', return_value=(distance, edge + 1)):
                self.assertEqual(sv._plan_modes(big, True, True, True, True)[4], forced)
                self.assertEqual(sv._plan_modes(big, True, True, False, True)[4], rows * cols <= 92 * 92)

    def test_anytime(self):
        """С пределом времени долгие поиски кончаются к сроку: вариант поисков по очереди с разнообразием лучей
        на поле 30 x 30 (без предела - минуты) к пределу через 20 с даёт полное решение (остаток - сборкой;
        его лучший префикс best_prefix бывает и короче: хвост сборки после обрыва дороже фишек, которые он ставит,
        поэтому проверяется само решение); задача процесса, не начатая к сроку, даёт None"""
        field, costs = random_field(random.Random(4), 30, 30), np.array([1, 1, 1, 1])
        most = field.size - (1 if ch.is_solvable(field) else 2)
        try:
            sv.deadline, sv.reserve = time.monotonic() + 20, 3.0
            start = time.monotonic()
            with mock.patch.object(sv, 'best_prefix', side_effect=lambda field, costs, moves: moves):
                found = sv._candidates(field, costs, 'rounds', (3, field.size, sv.ROUNDS_SWEEPS, True, 64))
            spent = time.monotonic() - start
            # решение и по одному с окнами на поздней стадии (None - окон не было)
            self.assertEqual(len(found), 1 + len(sv.ROUNDS_WINDOWS))
            self.assertIsNotNone(found[0])
            self.assertTrue(sv.interrupted)
            self.assertEqual(sv._task(time.time() - 1, 0.0, sv.TASK_START_SHARE, pause, field, costs, 5), (None, True))
            self.assertEqual(sv._task(None, 0.0, sv.TASK_START_SHARE, pause, field, costs, 0), (0, False))
        finally:
            sv.deadline, sv.reserve, sv.interrupted = None, 0.0, False
        self.assertLess(spent, 20)
        for moves in found:
            if moves is not None:
                self.assertEqual(ch.check_order(field, costs, moves).placed, most)

    def test_deadline(self):
        """Предел времени: по очереди задачи после срока не начинаются (первой идёт последняя задача списка,
        она начинается и ближе к сроку), а в процессах не законченные к сроку прерываются (готовая задача есть
        в ответе, долгая - None, процессы остановлены); solve после срока даёт ответ _solve_general"""
        rng = random.Random(5)
        field, costs = random_field(rng, 5, 5), np.array([1, 1, 1, 1])
        calls = []

        def call(f, c, x):
            calls.append(x)
            time.sleep(x)
            return x

        try:
            sv.deadline = time.monotonic() - 1
            found = sv._run(field, costs, [('Задача', call, (1,))])
            self.assertEqual((found, calls, sv.interrupted), ([None], [], True))
            moves = sv.solve(field, costs)
            general, name, portfolio = sv._solve_general(field, costs, details=True)
            self.assertEqual((moves, sv.answer_method), (general, name))
            self.assertGreater(portfolio, 0)    # 11 вариантов сборки после первого
            sv.interrupted = False
            # задачи начинаются, пока до срока больше двух запасов (4 с): последняя идёт 2 с, и первая уже не начата
            sv.deadline, sv.reserve = time.monotonic() + 5, 2.0
            found = sv._run(field, costs, [('Первая', call, (0,)), ('Последняя', call, (2,))])
            self.assertEqual((found, calls, sv.interrupted), ([None, 2], [2], True))
            # самая первая задача начинается и при 1,25 запаса до срока (3 с), следующие - нет
            calls.clear()
            sv.deadline = time.monotonic() + 3
            found = sv._run(field, costs, [('Вторая', call, (0,)), ('Первая', call, (0,))])
            self.assertEqual((found, calls), ([None, 0], [0]))
            # в процессах так же: первые задачи - по одной на процесс (здесь один), следующие к сроку не начинаются
            sv.deadline, sv.reserve = time.monotonic() + 19, 10.0
            with sv._pool(1) as pool:
                found = sv._run(field, costs, [('Вторая', pause, (0,)), ('Первая', pause, (0,))], pool)
            self.assertEqual(found, [None, 0])
            sv.interrupted, sv.reserve = False, 0.0
            sv.deadline = time.monotonic() + 10
            start = time.monotonic()
            with sv._pool(2) as pool:
                found = sv._run(field, costs, [('Быстрая', pause, (0,)), ('Долгая', pause, (600,))], pool)
            self.assertEqual((found, sv.interrupted), ([0, None], True))
            self.assertLess(time.monotonic() - start, 60)
            self.assertEqual(multiprocessing.active_children(), [])
        finally:
            sv.deadline, sv.reserve, sv.interrupted = None, 0.0, False

    def test_worker_count(self):
        """Процессов хотя бы один и не больше, чем ядер (физических, если их число известно, и MAX_WORKERS); если
        доступной памяти мало - по WORKER_MEMORY на процесс"""
        cores = min(sv._physical_cores() or os.cpu_count() or 1, sv.MAX_WORKERS)
        self.assertTrue(1 <= sv.worker_count() <= cores)
        for memory, want in ((3 * sv.WORKER_MEMORY + 1, min(3, cores)), (0, 1), (None, cores)):
            with mock.patch.object(sv, '_available_memory', return_value=memory):
                self.assertEqual(sv.worker_count(), want)
        for physical, want in ((None, sv.MAX_WORKERS), (4, 4)):     # 4 ядра - 128 логических процессоров не в счёт
            with mock.patch.object(os, 'cpu_count', return_value=128), \
                    mock.patch.object(sv, '_physical_cores', return_value=physical), \
                    mock.patch.object(sv, '_available_memory', return_value=None):
                self.assertEqual(sv.worker_count(), want)
        self.assertGreater(sv._available_memory(), 0)

    def test_physical_cores(self):
        """Физических ядер не больше логических процессоров; в Linux логические процессоры одного ядра (общий список
        thread_siblings_list) считаются одним ядром"""
        physical = sv._physical_cores()
        self.assertTrue(physical is None or 1 <= physical <= (os.cpu_count() or 1))
        siblings = {0: '0,2\n', 1: '1,3\n', 2: '0,2\n', 3: '1,3\n', 4: '4\n'}

        def topology(path, *args, **kwargs):
            return io.StringIO(siblings[int(path.split('/cpu/cpu')[1].split('/')[0])])

        with mock.patch.object(sv.sys, 'platform', 'linux'), \
                mock.patch.object(sv, 'open', topology, create=True), \
                mock.patch.object(os, 'sched_getaffinity', create=True) as affinity:
            for cpus, want in (({0, 1, 2, 3}, 2), ({0, 2}, 1), ({0, 1, 2, 3, 4}, 3)):
                affinity.return_value = cpus
                self.assertEqual(sv._physical_cores(), want)


class TestExactSearch(unittest.TestCase):
    def test_optimum_4x4(self):
        """Поля 4 x 4 с оптимумом, найденным отдельным точным решателем (IDA* на C с базами шаблонов): нерешаемое
        поле Матвея (раньше 1332) и решаемое поле, где раньше было на 2 хода больше"""
        for rows, costs, want in (([[13, 11, 1, 10], [4, 12, 6, 15], [9, 14, 5, 3], [8, E, 7, 2]], [2, 1, 1, 1], 1333),
                                  ([[4, E, 15, 14], [5, 13, 6, 8], [7, 1, 11, 12], [9, 2, 3, 10]], [1, 1, 1, 1], 1447)):
            field, costs = np.array(rows), np.array(costs)
            with self.subTest(field=rows):
                self.assertEqual(ch.check_order(field, costs, sv.solve(field, costs)).target, want)

    def test_bound(self):
        """Поле 3 x 5, перемешанное ходами: поиск находит решение не длиннее перемешивания (цены 1),
        а с границей, равной стоимости найденного, - ничего (дешевле нет); оба поиска закончены"""
        rng = random.Random(31)
        for steps in (30, 60):
            field = scrambled_field(rng, 3, 5, steps)
            for costs in (np.array([1, 1, 1, 1]), np.array([rng.randint(1, 4) for _ in range(4)])):
                with self.subTest(steps=steps, costs=costs.tolist()):
                    moves, done = sv.exact_search(field, costs, 10**6)
                    self.assertTrue(done)
                    result = ch.check_order(field, costs, moves)
                    self.assertEqual(result.placed, 14)
                    if costs.max() == 1:
                        self.assertLessEqual(len(moves), steps)
                    self.assertEqual(sv.exact_search(field, costs, result.cost), (None, True))

    def test_small_shapes(self):
        """Поля 3 x 4, 2 x 6, 5 x 3, 2 x 7 (и нерешаемые): решение не хуже быстрого и ставит все фишки,
        какие можно"""
        rng = random.Random(32)
        for rows, cols in ((3, 4), (2, 6), (5, 3), (2, 7)):
            field = random_field(rng, rows, cols)
            costs = np.array([rng.randint(1, 5) for _ in range(4)])
            with self.subTest(field=field.tolist(), costs=costs.tolist()):
                most = rows*cols - (1 if ch.is_solvable(field) else 2)
                quick = ch.check_order(field, costs, sv._quick_solve(field, costs)).target
                moves, done = sv.exact_search(field, costs, 100*most - quick)
                self.assertTrue(done)
                if moves is not None:
                    result = ch.check_order(field, costs, moves)
                    self.assertIn(result.placed, (most, most-1))
                    self.assertGreater(result.target, quick)

    def test_fewer_tiles_bound(self):
        """Нижняя оценка решений с меньшим P: на собранном поле таких решений нет, у поля с одной фишкой
        не на месте - 100 (так её и оставить)"""
        solved = np.array(list(range(1, 12)) + [E]).reshape(3, 4)
        costs = np.array([1, 2, 3, 4])
        self.assertEqual(sv.fewer_tiles_bound(solved, costs, 11, 2), float('inf'))
        field = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, E, 11]])
        self.assertEqual(sv.fewer_tiles_bound(field, costs, 11, 1), 100)


class TestProgress(unittest.TestCase):
    def test_solver_reports(self):
        """Решатель сообщает об этапах и ходе сборки. На поле больше 100 x 100, где полная сборка заведомо
        не окупится (ход стоит 60), она пропускается"""
        calls = []
        sv.progress = lambda text, stage: calls.append((text, stage))
        try:
            rng = random.Random(9)
            sv.solve(random_field(rng, 12, 12), np.array([1, 1, 1, 1]))
            self.assertEqual(calls[0], ('Сборка по линиям (вариант 1 из 12)', True))
            self.assertIn(('собрано линий 0 из 19, ходов 0', False), calls)
            self.assertIn(('Очень широкий лучевой поиск с приоритетом дальних фишек', True), calls)
            calls.clear()
            field, costs = random_field(rng, 101, 101), np.array([60, 60, 60, 60])
            moves = sv.solve(field, costs)
            self.assertTrue(calls[0][0].startswith('Полная сборка пропущена'))
            self.assertFalse(any(text.startswith('Сборка по линиям') for text, _ in calls))
            self.assertGreaterEqual(ch.check_order(field, costs, moves).target, ud.TILE_REWARD * ch.count_placed(field))
            self.assertEqual(sv.answer_method, 'Жадная установка фишек' if moves else sv.NO_MOVES_METHOD)
        finally:
            sv.progress = None

    def test_full_solve_bounds(self):
        """Нижняя оценка полной сборки: 2 едет вправо (цена 4), 1 - влево (3); выигрыш - за 2 фишки не на местах"""
        field = np.array([[2, 1], [3, E]])
        self.assertEqual(sv.full_solve_bounds(field, np.array([1, 2, 3, 4])), (7, 200))

    def test_shared_tables(self):
        """Таблицы Board общие у полей с теми же размерами и ценами, состояние поля - своё"""
        rng = random.Random(10)
        costs = np.array([1, 2, 3, 4])
        a, b = sv.Board(random_field(rng, 5, 6), costs), sv.Board(random_field(rng, 5, 6), costs)
        self.assertIs(a.nbrs, b.nbrs)
        self.assertIsNot(a.cells, b.cells)
        self.assertIsNot(a.away, b.away)
        self.assertIsNot(sv.Board(random_field(rng, 5, 6), np.array([1, 1, 1, 1])).nbrs, a.nbrs)

    def test_console_file(self):
        """Вывод не в терминал: строка на этап, последнее сообщение о ходе этапа - перед следующим этапом
        (сообщения выводятся не чаще раза в 10 секунд)"""
        out = io.StringIO()
        progress = ConsoleProgress(out)
        progress('Этап 1', True)
        progress('сделано 1')
        progress('сделано 2')
        progress('Этап 2', True)
        progress.done()
        lines = [line[9:] for line in out.getvalue().splitlines()]     # без времени "[  0:00] "
        self.assertEqual(lines, ['Этап 1', 'Этап 1: сделано 2', 'Этап 2', 'Решение готово'])

    def test_console_terminal(self):
        """В терминале строка этапа обновляется на месте (возврат каретки), остаток более длинной прежней
        строки затирается"""
        class Terminal(io.StringIO):
            def isatty(self):
                return True
        out = Terminal()
        progress = ConsoleProgress(out)
        progress.period = 0     # каждое сообщение выводится сразу
        progress('Этап 1', True)
        progress('сделано 10 из 10')
        progress('сделано 2')
        progress('Этап 2', True)
        progress.done()
        screen = []     # что видно в терминале: каждый вывод после возврата каретки пишется поверх строки
        for line in out.getvalue().split('\n'):
            shown = ''
            for part in line.split('\r'):
                shown = part + shown[len(part):]
            screen.append(shown[9:].rstrip())
        self.assertEqual(screen, ['Этап 1: сделано 2', 'Этап 2', 'Решение готово', ''])


def _blank_walks(field):
    """Все пути свободной клетки по линейке от её места до каждой клетки"""
    flat = field.flatten().tolist()
    horizontal = field.shape[0] == 1
    z = flat.index(E)
    for end in range(len(flat)):
        cells, zz, order = flat[:], z, []
        while zz != end:
            j = zz + (1 if end > zz else -1)
            if horizontal:
                direction = ud.LEFT_IVAL if j > zz else ud.RIGHT_IVAL
            else:
                direction = ud.UP_IVAL if j > zz else ud.DOWN_IVAL
            order.append([cells[j], direction])
            cells[zz], cells[j], zz = cells[j], E, j
        yield order


if __name__ == '__main__':
    unittest.main()
