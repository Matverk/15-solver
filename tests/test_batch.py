"""Проверки пакетного запуска без настоящего поиска, CUDA и ожидания таймеров.

Запуск из корня: python -m unittest discover -s tests -p test_batch.py
"""
import contextlib
import io
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

import defines as ud
import solve_all as batch


def write_case(path, order=None, reported=0, board='1 2 3\n4 = 5', costs='1 1 1 1'):
    """Малое поле в одном ходе от цели; без ORDER это вход, с ORDER — ответ."""
    text = (f'-- Значение целевой функции: {reported}\nDATA\nSIZE 2 3\n'
            f'{board}\n/\nCOST\n{costs}\n/\n')
    if order is not None:
        text += f'ORDER\n{order}\n/\n'
    Path(path).write_text(text, encoding='utf-8')


class TestBatchAnswers(unittest.TestCase):
    def test_answer_is_checked_against_input(self):
        """Заголовок F не заменяет проверку ходов, поля, цен и полной сборки."""
        with tempfile.TemporaryDirectory() as folder:
            test, answer = Path(folder, 'test.txt'), Path(folder, 'answer.txt')
            write_case(test)
            write_case(answer, '5 L', reported=999999)
            self.assertEqual(batch.answer_f(answer, test), 499)
            self.assertEqual(batch.answer_f(answer, test, force=True), 499)
            write_case(answer, '', reported=999999)
            self.assertEqual(batch.answer_f(answer, test), 400)
            self.assertIsNone(batch.answer_f(answer, test, force=True))
            for changes in ({'order': '5 R'}, {'board': '1 2 3\n4 5 ='}, {'costs': '2 1 1 1'}):
                with self.subTest(changes=changes):
                    kw = dict(order='5 L', reported=999999)
                    kw.update(changes)
                    write_case(answer, **kw)
                    self.assertIsNone(batch.answer_f(answer, test))

    def test_existing_best_survives_worse_failed_or_invalid_candidate(self):
        """Каждый запуск пишет во временный файл; лучший старый ответ сохраняется побайтно."""
        cases = [('worse', '', 0), ('failed', '5 L', 1), ('invalid', '5 R', 0)]
        for name, order, code in cases:
            with self.subTest(candidate=name), tempfile.TemporaryDirectory() as folder:
                test = Path(folder, 'test.txt')
                out = Path(str(test) + ud.DEFAULT_OUT_FNAME_SUFFIX)
                write_case(test)
                write_case(out, '5 L', reported=499)
                before = out.read_bytes()

                def run(test_path, candidate, seconds, extra, log, left):
                    self.assertNotEqual(candidate, str(out))
                    self.assertEqual(out.read_bytes(), before)
                    write_case(candidate, order, reported=999999)
                    return 1.0, False, '', code

                with mock.patch.object(batch, 'run', side_effect=run) as runner, \
                        mock.patch.object(batch.time, 'monotonic', return_value=0.0), \
                        contextlib.redirect_stdout(io.StringIO()):
                    batch.main([folder, '-T', '30'])
                self.assertEqual(runner.call_count, 1)
                self.assertEqual(out.read_bytes(), before)

    def test_best_first_round_survives_second_round(self):
        """Успешный, но худший ответ второго круга не затирает лучший из первого."""
        with tempfile.TemporaryDirectory() as folder:
            test = Path(folder, 'test.txt')
            out = Path(str(test) + ud.DEFAULT_OUT_FNAME_SUFFIX)
            write_case(test)
            calls = []

            def run(test_path, candidate, seconds, extra, log, left):
                calls.append(candidate)
                write_case(candidate, '5 L' if len(calls) == 1 else '', reported=999999)
                return 1.0, len(calls) == 1, '', 0

            with mock.patch.object(batch, 'run', side_effect=run), \
                    mock.patch.object(batch.time, 'monotonic', return_value=0.0), \
                    contextlib.redirect_stdout(io.StringIO()):
                batch.main([folder, '-T', '100'])
            self.assertEqual(len(calls), 2)
            self.assertNotEqual(calls[0], calls[1])
            self.assertEqual(batch.answer_f(out, test), 499)

    def test_force_rejects_partial_candidate_and_ignores_old_partial(self):
        """Неполный ответ нельзя выдать за результат --force, даже если он уже был в папке."""
        with tempfile.TemporaryDirectory() as folder:
            test = Path(folder, 'test.txt')
            out = Path(str(test) + ud.DEFAULT_OUT_FNAME_SUFFIX)
            write_case(test)
            write_case(out, '', reported=400)
            before = out.read_bytes()

            def run(test_path, candidate, seconds, extra, log, left):
                write_case(candidate, '', reported=999999)
                return 1.0, False, '', 0

            printed = io.StringIO()
            with mock.patch.object(batch, 'run', side_effect=run), \
                    mock.patch.object(batch.time, 'monotonic', return_value=0.0), \
                    contextlib.redirect_stdout(printed):
                batch.main([folder, '-T', '30', '--force'])
            self.assertEqual(out.read_bytes(), before)
            self.assertIn('нет ответа', printed.getvalue())
            self.assertIn('Сумма F: 0', printed.getvalue())
            self.assertNotIn('в ответе:      400', printed.getvalue())


class TestBatchBudget(unittest.TestCase):
    def test_no_new_jobs_after_total_is_exhausted(self):
        """Истёкший общий предел блокирует и следующий тест, и повтор первого."""
        with tempfile.TemporaryDirectory() as folder:
            write_case(Path(folder, 'a.txt'))
            write_case(Path(folder, 'b.txt'))
            now = [0.0]

            def run(test, out, seconds, extra, log, left):
                now[0] += 11.0
                return 11.0, True, batch.INTERRUPTED_MARK, 2

            with mock.patch.object(batch, 'run', side_effect=run) as runner, \
                    mock.patch.object(batch.time, 'monotonic', side_effect=lambda: now[0]), \
                    contextlib.redirect_stdout(io.StringIO()):
                batch.main([folder, '-T', '10'])
            self.assertEqual(runner.call_count, 1)
            self.assertEqual(Path(runner.call_args.args[0]).name, 'a.txt')
            self.assertLessEqual(runner.call_args.args[-1], 10.0)

    def test_subprocess_timeout_is_capped_by_remaining_total(self):
        """Импорт и завершение дочернего процесса входят в общий оставшийся срок."""
        proc = mock.Mock(returncode=0)
        proc.communicate.return_value = (b'', None)
        with mock.patch.object(batch.subprocess, 'Popen', return_value=proc), \
                mock.patch.object(batch, 'cells_of', return_value=10000), \
                mock.patch.object(batch.time, 'monotonic', side_effect=[100.0, 102.0, 104.0]):
            result = batch.run('test.txt', 'answer.txt', 60, [], io.StringIO(), left=7, timeout=600)
        proc.communicate.assert_called_once_with(timeout=5.0)
        self.assertEqual(result, (4.0, False, '', 0))

    def test_expired_budget_does_not_start_subprocess(self):
        with mock.patch.object(batch.subprocess, 'Popen') as popen:
            spent, cut, text, code = batch.run('test.txt', 'answer.txt', 60, [], io.StringIO(), left=0)
        popen.assert_not_called()
        self.assertEqual((spent, cut, code), (0.0, True, 2))
        self.assertIn(batch.KILLED_MARK, text)

    def test_exit_two_retries_without_relying_on_progress_text(self):
        proc = mock.Mock(returncode=2)
        proc.communicate.return_value = (b'No completed solution', None)
        with mock.patch.object(batch.subprocess, 'Popen', return_value=proc), \
                mock.patch.object(batch, 'cells_of', return_value=6), \
                mock.patch.object(batch.time, 'monotonic', return_value=0.0):
            _, cut, _, code = batch.run('test.txt', 'answer.txt', 1, [], io.StringIO(), left=5)
        self.assertTrue(cut)
        self.assertEqual(code, 2)

    def test_timeout_kills_child_and_marks_retry(self):
        proc = mock.Mock(returncode=-9)
        proc.communicate.side_effect = [subprocess.TimeoutExpired('main.py', 1), (b'', None)]
        with mock.patch.object(batch.subprocess, 'Popen', return_value=proc), \
                mock.patch.object(batch, '_kill') as kill, \
                mock.patch.object(batch, 'cells_of', return_value=6), \
                mock.patch.object(batch.time, 'monotonic', return_value=0.0):
            _, cut, text, _ = batch.run('test.txt', 'answer.txt', 1, [], io.StringIO(), left=1)
        kill.assert_called_once_with(proc)
        self.assertTrue(cut)
        self.assertIn(batch.KILLED_MARK, text)

    def test_invalid_total_is_rejected_before_running(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(batch, 'run') as runner:
            write_case(Path(folder, 'test.txt'))
            for total in ('0', '-1', 'nan', 'inf', '-inf'):
                with self.subTest(total=total), self.assertRaises(SystemExit):
                    batch.main([folder, '-T', total])
            runner.assert_not_called()


class TestBatchArguments(unittest.TestCase):
    def test_flags_forwarded_and_relative_folder_resolved(self):
        with tempfile.TemporaryDirectory() as folder:
            test = Path(folder, 'test.txt')
            write_case(test)
            extra = ['--force', '--cpu', '-mp', '3', '--gpu-rounds', 'full', '--gpu-budget', 'adaptive']
            relative = os.path.relpath(folder)
            with mock.patch.object(batch, 'run', return_value=(1.0, False, '', 0)) as runner, \
                    mock.patch.object(batch.time, 'monotonic', return_value=0.0), \
                    contextlib.redirect_stdout(io.StringIO()):
                batch.main([relative, '-T', '30'] + extra)
            self.assertEqual(runner.call_count, 1)
            args = runner.call_args.args
            self.assertEqual(args[0], str(test.resolve()))
            self.assertTrue(os.path.isabs(args[1]))
            self.assertEqual(args[3], extra)


if __name__ == '__main__':
    unittest.main()
