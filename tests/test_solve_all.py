"""Пакетный запуск: python -m unittest discover -s tests -p test_solve_all.py"""
import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

import checker as ch
import defines as ud
import main
import tools.solve_all as sa


class BatchForce(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.test = self.folder / 'test.txt'
        self.out = Path(str(self.test) + ud.DEFAULT_OUT_FNAME_SUFFIX)
        self.part = Path(str(self.test) + '.part.txt')
        self.field = np.array([[1, 2], [ud.EMPTY_CELL_VALUE, 3]])
        self.costs = np.array([1000] * 4)
        self.direct = [[3, ud.LEFT_IVAL]]
        self.detour = self.direct + [[3, ud.RIGHT_IVAL], [3, ud.LEFT_IVAL]]
        self.save(self.test, [])

    def save(self, path, moves, field=None, costs=None, header=None):
        field = self.field if field is None else field
        costs = self.costs if costs is None else costs
        value = ch.check_order(field, costs, moves).target if header is None else header
        main.writeout_result(path, value, field, costs, moves)

    def batch(self, *args):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            sa.main([str(self.folder), '-T', '100', '--cpu', '-mp', '1', *args])
        return printed.getvalue()

    def test_ordinary_mode_keeps_header_and_partial_answer(self):
        self.save(self.out, [], header=123)
        self.assertEqual(sa.answer_f(self.out, self.test), 123)
        self.assertIsNone(sa.answer_f(self.out, self.test, force=True))

    def test_batch_forwards_selected_opencl_device(self):
        flag = ud.OPENCL_ARG[0]
        with mock.patch.object(sa, 'run', return_value=(0.1, False, '', 0)) as run, contextlib.redirect_stdout(io.StringIO()):
            sa.main([str(self.folder), '-T', '100', flag, '4:2'])
        self.assertEqual(run.call_args.args[3], [flag, '4:2'])

    def test_force_uses_actual_cost_not_header(self):
        self.save(self.out, self.direct, header=999999)
        self.assertEqual(sa.answer_f(self.out, self.test, force=True), -700)

    def test_force_rejects_foreign_field_costs_and_invalid_order(self):
        solved = np.array([[1, 2], [3, ud.EMPTY_CELL_VALUE]])
        cases = (([], solved, self.costs),
                 (self.direct, self.field, np.array([1, 1, 1, 1])),
                 ([[1, ud.UP_IVAL]], self.field, self.costs))
        for moves, field, costs in cases:
            with self.subTest(field=field.tolist(), costs=costs.tolist(), moves=moves):
                self.save(self.out, moves, field, costs, header=999999)
                self.assertIsNone(sa.answer_f(self.out, self.test, force=True))

    def test_aliases_keep_best_complete_answer_in_both_orders(self):
        for alias in ud.FORCE_SOLVE_ARG:
            for first, second in ((self.detour, self.direct), (self.direct, self.detour)):
                with self.subTest(alias=alias, first=first):
                    calls = []

                    def run(test, out, seconds, extra, log, left=None):
                        self.assertIn(alias, extra)
                        self.assertIn('--cpu', extra)
                        self.assertEqual(extra[extra.index('-mp') + 1], '1')
                        self.save(out, first if not calls else second)
                        calls.append(out)
                        return 1.0, len(calls) == 1, '', 0

                    with mock.patch.object(sa, 'run', side_effect=run):
                        printed = self.batch(alias)
                    self.assertEqual(len(calls), 2)
                    self.assertEqual(sa.answer_f(self.out, self.test, force=True), -700)
                    self.assertFalse(self.part.exists())
                    self.assertIn('Сумма F: -700', printed)

    def test_failed_first_run_does_not_accept_stale_force_answer(self):
        self.save(self.out, self.direct)
        saved = self.out.read_bytes()
        failed = (0.1, False, '[ОШИБКА] Ошибка запуска\n', 1)
        with mock.patch.object(sa, 'run', return_value=failed):
            self.assertIn('Сумма F: 0', self.batch('-f'))
            self.assertIn('Сумма F: -700', self.batch())  # прежний режим читает оставшийся файл
        self.assertEqual(self.out.read_bytes(), saved)

    def test_failed_second_run_does_not_promote_stale_part(self):
        self.save(self.part, self.direct)
        calls = []

        def run(test, out, seconds, extra, log, left=None):
            calls.append(out)
            if len(calls) == 1:
                self.save(out, self.detour)
                return 1.0, True, '', 0
            return 0.1, False, '[ОШИБКА] Ошибка запуска\n', 1

        with mock.patch.object(sa, 'run', side_effect=run):
            printed = self.batch('-f')
        self.assertEqual(sa.answer_f(self.out, self.test, force=True), -2700)
        self.assertFalse(self.part.exists())
        self.assertIn('Сумма F: -2700', printed)

    def test_warmup_removes_only_force_flags(self):
        extra = ['--cpu', '-mp', '2', *ud.FORCE_SOLVE_ARG]
        with mock.patch.object(sa, 'run', return_value=(1.0, False, '', 0)) as run:
            self.assertEqual(sa.warm_up(extra, io.StringIO()), 1.0)
        self.assertEqual(run.call_args.args[3], ['--cpu', '-mp', '2'])
        self.assertEqual(extra, ['--cpu', '-mp', '2', *ud.FORCE_SOLVE_ARG])

    def test_real_main_receives_force(self):
        for alias in ud.FORCE_SOLVE_ARG:
            with self.subTest(alias=alias):
                _, _, text, code = sa.run(str(self.test), str(self.out), 0,
                                         ['--cpu', '-mp', '1', alias], io.StringIO(), timeout=30)
                self.assertEqual(code, 0, text)
                self.assertEqual(sa.answer_f(self.out, self.test, force=True), -700)

    def test_script_starts_from_any_folder_with_relative_path(self):
        """Настоящий запуск файла из чужого каталога: импорт модулей корня и относительный путь к тестам."""
        env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
        env['PYTHONIOENCODING'] = 'utf-8'
        done = subprocess.run([sys.executable, sa.__file__, self.folder.name, '-T', '100', '--cpu', '-mp', '1', '-f'],
                              cwd=self.folder.parent, env=env, capture_output=True, encoding='utf-8', timeout=90)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn('Сумма F: -700', done.stdout)
        self.assertEqual(sa.answer_f(self.out, self.test, force=True), -700)

    def test_compiled_checks_cache_of_project_root(self):
        """Готовый машинный код ищется рядом с модулями корня, устаревший или неполный не считается."""
        self.assertTrue((Path(sa.ROOT) / 'fastbeam.py').is_file())
        cache = self.folder / '__pycache__'
        cache.mkdir()
        with mock.patch.object(sa, 'ROOT', str(self.folder)):
            for name in ('fastbeam', 'fastpolish', 'fastwindow', 'fastline'):
                source, code = self.folder / f'{name}.py', cache / f'{name}.run-1.py314.nbi'
                source.touch()
                self.assertFalse(sa.compiled())
                code.touch()
                os.utime(source, (1000, 1000))
                os.utime(code, (2000, 2000))
            self.assertTrue(sa.compiled())
            os.utime(self.folder / 'fastbeam.py', (3000, 3000))
            self.assertFalse(sa.compiled())

    def test_unsolvable_test_reports_error_without_accepting_old_output(self):
        self.save(self.out, self.direct)
        self.save(self.test, [], field=np.array([[2, 1], [3, ud.EMPTY_CELL_VALUE]]))
        printed = self.batch('--force')
        self.assertIn('Сумма F: 0', printed)
        self.assertIn('нельзя собрать поле полностью', printed)
        self.assertIsNone(sa.answer_f(self.out, self.test, force=True))


if __name__ == '__main__':
    unittest.main()
