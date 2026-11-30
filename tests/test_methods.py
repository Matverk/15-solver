"""Проверки диагностического CLI для рабочих цен плана и общей доводки."""
from contextlib import redirect_stdout
import io
import unittest
from unittest.mock import patch

import numpy as np

import defines as ud
import solver as sv
from tools import methods


class MethodsReport(unittest.TestCase):
    """Проверяет оценку каждого этапа и сохранение пути, который выбрал решатель."""

    def test_original_and_mean_plans_report_their_own_prices(self):
        """Одинаковые названия задач различимы по параметрам, а F работника подписана ценами его плана."""
        field = np.array([[1, 2], [ud.EMPTY_CELL_VALUE, 3]])
        costs = np.array([1, 1, 8, 0])
        moves = [[3, ud.LEFT_IVAL]]
        plan = [('Поиск', 'begin', ('beam', {'far': far})) for far in (0.1, 0.3)]
        output = io.StringIO()

        def candidate(field, prices, kind, param):
            """Отдаёт оба варианта с одинаковой F для проверки штатного приоритета при равенстве."""
            return moves, 0, [(0, 300 - int(prices[2]))]

        with patch.multiple(methods, outer_field=field, outer_costs=tuple(costs)), \
                patch.object(sv, '_run', methods.report_tasks), patch.object(sv, '_best_candidates', candidate), \
                patch.object(sv, 'deadline', None), redirect_stdout(output):
            original = methods.report(field, costs, plan, None)
            mean = methods.report(field, np.full(4, 3, dtype=np.int64), plan, None)
        for winner in (original, mean):
            self.assertIs(winner[0][0], moves)
            self.assertEqual(winner[0][1], 'Поиск')
        log = output.getvalue()
        self.assertIn('исходные цены (1, 1, 8, 0)', log)
        self.assertIn('выровненные цены (3, 3, 3, 3)', log)
        self.assertEqual(log.count('[ЗАДАЧА]'), 4)
        self.assertEqual(log.count('F работника = 292'), 2)
        self.assertEqual(log.count('F работника = 297'), 2)
        self.assertIn("'far': 0.3", log)
        self.assertEqual(log.count('Победитель плана до общей доводки: #1 Поиск'), 2)

    def test_finish_parameter_only_reads_path_length(self):
        """Название задачи доводки не сериализует путь даже при включённой трассировке."""
        class Route(list):
            def __repr__(self):
                """Запрещает разворачивать путь в текст и моделирует длинный маршрут."""
                raise AssertionError('Ходы целиком попали в журнал')

        self.assertEqual(methods.task_parameters('finish', Route([1, 2])), 'finish, исходных ходов 2')

    def test_column_order_reports_details_only_for_outer_field(self):
        """Диагностика печатает выигрыш, точки и причину пропуска, сохраняя результат штатного поиска."""
        field = np.array([[1, 2, 3], [4, ud.EMPTY_CELL_VALUE, 5]])
        costs = (1, 2, 3, 1)
        detour = [[4, ud.RIGHT_IVAL], [4, ud.LEFT_IVAL], [5, ud.LEFT_IVAL]]
        search = sv.columnorder.improve_tail
        output = io.StringIO()
        with patch.object(methods, 'outer_field', field), redirect_stdout(output):
            stats = sv.columnorder.TailStats()
            result = methods.report_column_order(search, field, costs, detour, True, stats=stats)
            self.assertEqual(result, [[5, ud.LEFT_IVAL]])
            self.assertEqual(stats.placed, field.size - 1)
            self.assertIs(methods.report_column_order(search, field, costs, detour, True, 0), detour)
            logged = output.getvalue()
            self.assertEqual(methods.report_column_order(search, field.copy(), costs, detour, True), result)
            self.assertEqual(output.getvalue(), logged)
        self.assertIn('Поиск окончания по порядку фишек | F 493 -> 497 (+4) | ходов 3 -> 1', logged)
        self.assertIn(' с | точки=3/', logged)
        self.assertIn('исходный хвост от 0 [4R 4L 5L]', logged)
        self.assertIn('Поиск окончания по порядку фишек пропущен по времени', logged)

    def test_polish_and_early_exit_show_actual_scores(self):
        """Доводка сравнивает свои вход и выход; ранний ответ без планов сохраняет название и итоговую F."""
        field = np.array([[1, 2], [ud.EMPTY_CELL_VALUE, 3]])
        costs = np.ones(4, dtype=int)
        direct = [[3, ud.LEFT_IVAL]]
        detour = direct + [[3, ud.RIGHT_IVAL], [3, ud.LEFT_IVAL]]
        output = io.StringIO()
        with patch.object(methods, 'outer_field', field), redirect_stdout(output):
            result = methods.report_polish(lambda f, c, m: direct, sv.STAGE_DIRECT, field, costs, detour)
        self.assertIs(result, direct)
        self.assertRegex(output.getvalue(), r'Прямая доводка пути \| F 297 -> 299 \(\+2\) \| ходов 3 -> 1 \| \d+,\d{3} с')
        output = io.StringIO()
        def rebuild(f, c, m, until, *, shifted_offset=None):
            """Принимает срок и смещение с теми же параметрами, что и доводка."""
            self.assertEqual(until, 15.0)
            return direct
        with patch.object(methods, 'outer_field', field), redirect_stdout(output):
            self.assertIs(methods.report_polish(rebuild, 'Пересборка', field, costs, detour, 15.0), direct)
            methods.report_polish(rebuild, 'Вложенные окна', field, costs, detour, 15.0, shifted_offset=0)
        self.assertIn('Пересборка | F 297 -> 299 (+2)', output.getvalue())
        self.assertNotIn('Вложенные окна', output.getvalue())
        output = io.StringIO()

        def outer(f, c, m):
            """Вызывает внутри себя другой этап, как окна по всему пути - перестановку обходов."""
            return methods.report_polish(lambda f, c, m: direct, 'Внутренний этап', f, c, m)

        def broken(f, c, m):
            """Прерывает этап ошибкой."""
            raise RuntimeError('сбой')

        with patch.object(methods, 'outer_field', field), redirect_stdout(output):
            self.assertIs(methods.report_polish(outer, 'Внешний этап', field, costs, detour), direct)
            with self.assertRaisesRegex(RuntimeError, 'сбой'):
                methods.report_polish(broken, 'Сбойный этап', field, costs, detour)
            methods.report_polish(lambda f, c, m: m, 'Следующий этап', field, costs, detour)
        self.assertEqual([line.split(' | ')[0] for line in output.getvalue().splitlines() if line],
                         ['[ДОВОДКА] Внешний этап', '[ДОВОДКА] Следующий этап'])
        solved = np.array([[1, 2], [3, ud.EMPTY_CELL_VALUE]])
        with patch.object(sv, 'answer_method', None), redirect_stdout(output):
            self.assertEqual(methods.report_solve(solved, costs, force=True), [])
        self.assertIn('[ИТОГ] F = 300, ходов 0, метод: Поле уже собрано', output.getvalue())
        self.assertIsNone(methods.outer_field)

    def test_short_winner_keeps_variant_details_in_report(self):
        """Метод итогового пути одинаков в двух CLI, а диагностический победитель сохраняет параметры луча."""
        field = np.array([[1, 2], [ud.EMPTY_CELL_VALUE, 3]])
        costs = np.ones(4, dtype=int)
        direct = [[3, ud.LEFT_IVAL]]
        plan = [(sv.ZONED_ROUNDS_METHOD, 'rounds', (6, 4, 0, True, 64))]
        output = io.StringIO()
        with patch.object(sv, '_best_candidates', return_value=(direct, 0, [(0, 299)])), \
             patch.object(sv, 'deadline', None), redirect_stdout(output):
            for run in (sv._run_candidate_plan, methods.report):
                scores = []
                self.assertEqual(run(field, costs, plan, None, scores, short_winner=True),
                                 [(direct, sv.ZONED_ROUNDS_METHOD)])
                self.assertIn('разнообразие 64', scores[0][1])
        winner = next(line for line in output.getvalue().splitlines() if 'Победитель плана' in line)
        self.assertIn('отбор по зонам', winner)
        self.assertIn('луч в 6 раз шире', winner)

    def test_diagnostics_show_real_partial_score_in_windows_encoding(self):
        """При перенаправлении в Windows-1251 журнал выводит действительную F неполного пути и читаемую стрелку."""
        field = np.array([[1, 2], [ud.EMPTY_CELL_VALUE, 3]])
        sink = io.BytesIO()
        with io.TextIOWrapper(sink, encoding='cp1251', write_through=True) as stdout, redirect_stdout(stdout), \
             patch.object(methods, 'outer_field', field), patch.object(sv, '_force', True):
            methods.report_polish(lambda f,c,m: m, sv.STAGE_DIRECT, field, (1, 1, 1, 1), [])
            self.assertIn('F 200 -> 200 (0) | ходов 0 -> 0', sink.getvalue().decode('cp1251'))
