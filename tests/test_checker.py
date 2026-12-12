"""Тесты режима проверки. Запуск из корня репозитория: python -m unittest discover tests"""
import os
import random
import tempfile
import unittest
from collections import deque
from itertools import permutations

import numpy as np

import checker as ch
import defines as ud
from main import pop_time_limit, process_input_data

E = ud.EMPTY_CELL_VALUE
U, D, L, R = ud.UP_IVAL, ud.DOWN_IVAL, ud.LEFT_IVAL, ud.RIGHT_IVAL
REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def goal_field(rows, cols):
    """Конечное расположение: фишки по возрастанию, свободная клетка в правом нижнем углу"""
    return np.array(list(range(1, rows*cols)) + [E], dtype=int).reshape(rows, cols)


def legal_moves(field):
    """Все допустимые перемещения [фишка, направление] для поля"""
    rows, cols = field.shape
    blank_row, blank_col = np.argwhere(field == E)[0]
    moves = []
    for direction, (d_row, d_col) in ud.intdir2blank_offset.items():
        tile_row, tile_col = blank_row-d_row, blank_col-d_col   # фишка, которая может въехать в свободную клетку
        if 0 <= tile_row < rows and 0 <= tile_col < cols:
            moves.append([int(field[tile_row, tile_col]), direction])
    return moves


def reachable_from_goal(rows, cols):
    """Полный перебор (BFS): все расположения, достижимые из конечного"""
    start = tuple(goal_field(rows, cols).flatten())
    seen = {start}
    queue = deque([start])
    while queue:
        state = np.array(queue.popleft()).reshape(rows, cols)
        for move in legal_moves(state):
            nxt, _ = ch.apply_order(state, [move])
            key = tuple(nxt.flatten())
            if key not in seen:
                seen.add(key)
                queue.append(key)
    return seen


class TestExamples(unittest.TestCase):
    def test_slide_10(self):
        """Пример из условия: поле 2 x 3, F = 100 * 5 - 1 = 499"""
        field = np.array([[1, 2, 3], [4, E, 5]])
        result = ch.check_order(field, np.array([1, 1, 1, 1]), [[5, L]])
        self.assertEqual((result.placed, result.cost, result.target), (5, 1, 499))

    def test_input_file(self):
        """test-input.txt: 7 U и 11 L собирают поле 3 x 4, стоимость 1 (U) + 8 (L)"""
        field, costs, order = process_input_data(os.path.join(REPO_DIR, 'test-input.txt'))
        result = ch.check_order(field, costs, order)
        self.assertTrue((result.final_field == goal_field(3, 4)).all())
        self.assertEqual(result.moves_count.tolist(), [1, 0, 1, 0])
        self.assertEqual((result.placed, result.cost, result.target), (11, 9, 1091))

    def test_empty_order(self):
        field = np.array([[1, 2, 3], [4, E, 5]])
        result = ch.check_order(field, np.array([1, 1, 1, 1]), np.empty((0, 2), dtype=int))
        self.assertEqual((result.placed, result.cost, result.target), (4, 0, 400))

    def test_placed_ignores_blank(self):
        """Свободная клетка не фишка: P считается только по фишкам"""
        self.assertEqual(ch.count_placed(goal_field(3, 4)), 11)
        self.assertEqual(ch.count_placed(np.array([[E, 2], [3, 1]])), 2)


class TestInvalidOrder(unittest.TestCase):
    field = np.array([[1, 2, 3, 4], [5, 6, E, 8], [9, 10, 7, 11]])
    costs = np.array([1, 1, 1, 1])

    def assert_fails_at(self, order, move_no):
        with self.assertRaisesRegex(ch.OrderError, f'№{move_no}\\b'):
            ch.check_order(self.field, self.costs, order)

    def test_wrong_direction(self):
        self.assert_fails_at([[7, D]], 1)

    def test_not_adjacent(self):
        self.assert_fails_at([[7, U], [1, R]], 2)

    def test_no_such_tile(self):
        self.assert_fails_at([[7, U], [12, L]], 2)

    def test_missing_direction(self):
        self.assert_fails_at([[7, -1]], 1)

    def test_move_off_board(self):
        """Фишка у края не может уехать за поле, даже если свободная клетка с другой стороны"""
        field = np.array([[1, 2, 3], [4, 5, E]])
        with self.assertRaises(ch.OrderError):
            ch.check_order(field, self.costs, [[3, R]])

    def test_bad_field(self):
        with self.assertRaises(ValueError):
            ch.check_order(np.array([[1, 2, 7], [4, E, 5]]), self.costs, [])


class TestCosts(unittest.TestCase):
    def test_cost_per_direction(self):
        """Стоимости в файле в порядке U D L R"""
        field = goal_field(2, 2)
        order = [[2, D], [1, R], [3, U], [2, L]]    # свободная клетка по кругу
        result = ch.check_order(field, np.array([3, 5, 7, 11]), order)
        self.assertEqual(result.moves_count.tolist(), [1, 1, 1, 1])
        self.assertEqual(result.cost, 3 + 5 + 7 + 11)


class TestSolvability(unittest.TestCase):
    def test_against_bfs(self):
        """Инвариант решаемости совпадает с полным перебором на маленьких полях"""
        for rows, cols in [(2, 2), (2, 3), (3, 2), (2, 4), (1, 4), (4, 1), (1, 1)]:
            reachable = reachable_from_goal(rows, cols)
            for perm in permutations(list(range(1, rows*cols)) + [E]):
                field = np.array(perm).reshape(rows, cols)
                with self.subTest(field=perm):
                    self.assertEqual(ch.is_solvable(field), perm in reachable)

    def test_random_walk_is_solvable(self):
        rng = random.Random(1)
        for rows, cols in [(3, 3), (4, 5), (7, 3)]:
            field = goal_field(rows, cols)
            for _ in range(500):
                field, _ = ch.apply_order(field, [rng.choice(legal_moves(field))])
            self.assertTrue(ch.is_solvable(field))
            swapped = field.copy()      # перестановка двух фишек делает поле нерешаемым
            flat = swapped.reshape(-1)
            i, j = [k for k in range(flat.size) if flat[k] != E][:2]
            flat[i], flat[j] = flat[j], flat[i]
            self.assertFalse(ch.is_solvable(swapped))

    def test_undo_random_walk(self):
        """Обратная последовательность к случайному блужданию собирает поле: F = 100 * (N*M-1) - стоимость"""
        rng = random.Random(2)
        rows, cols = 5, 6
        field = goal_field(rows, cols)
        opposite = {U: D, D: U, L: R, R: L}
        walk = []
        for _ in range(300):
            move = rng.choice(legal_moves(field))
            field, _ = ch.apply_order(field, [move])
            walk.append(move)
        undo = [[tile, opposite[direction]] for tile, direction in reversed(walk)]
        result = ch.check_order(field, np.array([1, 2, 3, 4]), undo)
        self.assertTrue((result.final_field == goal_field(rows, cols)).all())
        self.assertEqual(result.target, 100 * (rows*cols-1) - result.cost)


class TestFiles(unittest.TestCase):
    def test_example_file_same_line_block_end(self):
        """Файл из примера условия: COST и конец блока в одной строке"""
        text = 'DATA\nSIZE 2 3\n1 2 3\n4 = 5\n/\nCOST\n1 1 1 1 /\nORDER\n5 L\n/\n'
        with tempfile.NamedTemporaryFile('wt', suffix='.txt', delete=False, encoding='utf-8') as f:
            f.write(text)
        try:
            field, costs, order = process_input_data(f.name)
        finally:
            os.remove(f.name)
        self.assertEqual(ch.check_order(field, costs, order).target, 499)

    def test_bom_and_windows_1251(self):
        """Файл с меткой BOM (Блокнот) и файл в Windows-1251 с русскими комментариями читаются"""
        text = 'DATA -- поле 2 x 3\r\nSIZE 2 3\r\n1 2 3\r\n4 = 5\r\n/\r\nORDER\r\n5 L -- влево\r\n/\r\n'
        for data in (b'\xef\xbb\xbf' + text.encode('utf-8'), text.encode('cp1251')):
            with tempfile.NamedTemporaryFile('wb', suffix='.txt', delete=False) as f:
                f.write(data)
            try:
                field, costs, order = process_input_data(f.name)
            finally:
                os.remove(f.name)
            self.assertEqual(ch.check_order(field, costs, order).target, 499)

    def test_digit_signs_not_numbers(self):
        """Знак, который str.isdigit() считает цифрой, а int() не принимает (например, ²), в поле, ценах и ORDER -
        ошибка формата с номером строки, а не сбой разбора"""
        cases = [('DATA\nSIZE 2 3\n1 2 3\n4 = 5²\n/\n', 4),
                 ('DATA\nSIZE 2 3\n1 2 3\n4 = 5\n/\nCOST\n1 1 1 1²\n/\n', 7),
                 ('DATA\nSIZE 2 3\n1 2 3\n4 = 5\n/\nORDER\n5² L\n/\n', 7)]
        for text, line in cases:
            with self.subTest(line=line, text=text):
                with tempfile.NamedTemporaryFile('wt', suffix='.txt', delete=False, encoding='utf-8') as f:
                    f.write(text)
                try:
                    with self.assertRaisesRegex(ValueError, f'Неверный формат входа в строке {line}:'):
                        process_input_data(f.name)
                finally:
                    os.remove(f.name)


if __name__ == '__main__':
    unittest.main()


class TestCommandLine(unittest.TestCase):
    def test_time_limit(self):
        """Предел времени решения (-t, --time, --time=) в любом месте убирается из аргументов (0 - без предела,
        не задан - None); без числа, с отрицательным, бесконечным числом или не числом - ошибка"""
        for args, want, rest in ((['in.txt'], None, ['in.txt']),
                                 (['in.txt', '-t', '60', 'out.txt'], 60, ['in.txt', 'out.txt']),
                                 (['--time', '2.5', 'in.txt'], 2.5, ['in.txt']),
                                 (['-t', '0', 'in.txt'], 0, ['in.txt']),
                                 (['in.txt', 'out.txt', '--time=90'], 90, ['in.txt', 'out.txt'])):
            self.assertEqual(pop_time_limit(args), want)
            self.assertEqual(args, rest)
        for args in (['in.txt', '-t'], ['--time=-5'], ['-t', 'abc'], ['-t', 'inf'], ['-t', 'nan']):
            with self.assertRaises(ValueError):
                pop_time_limit(args)
