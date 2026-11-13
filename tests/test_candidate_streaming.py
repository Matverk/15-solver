"""Потоковый выбор ответа освобождает пути и сохраняет оценки, полноту и приоритеты."""
from concurrent.futures import Future
from contextlib import redirect_stdout
import importlib
import io
import os
import sys
import unittest
from unittest import mock
import weakref

import numpy as np

import checker as ch
import defines as ud
import solver as sv


class TrackedMoves(list):
    """Список ходов со слабой ссылкой для проверки освобождения результата без замеров RSS."""


def worker_state(field, costs, value):
    """Возвращает метку value, режим полноты и PID; field и costs нужны для контракта задачи."""
    return value, sv._force, os.getpid()


class CandidateStreaming(unittest.TestCase):
    def setUp(self):
        """Изолирует настройки решателя и готовит поле с одним ходом до полного решения."""
        state = mock.patch.multiple(sv, _force=False, deadline=None, reserve=0.0,
                                    interrupted=False, workers=2, GPU_BEAM=False,
                                    all_methods=False, progress=None, answer_method=None)
        state.start()
        self.addCleanup(state.stop)
        self.field = np.arange(1, 13).reshape(3, 4)
        self.field[-1, -2:] = ud.EMPTY_CELL_VALUE, 11
        self.costs = np.ones(4, dtype=int)
        self.direct = [[11, ud.LEFT_IVAL]]
        self.detour = self.direct + [[11, ud.RIGHT_IVAL], [11, ud.LEFT_IVAL]]

    def collect(self, deliveries, costs=None):
        """Подаёт пары (индекс задачи, варианты) в заданном порядке; возвращает ответ, оценки и план."""
        plan, scores = [], []

        def deliver(field, prices, tasks, pool=None, on_result=None):
            """Передаёт синтетические окончательные варианты обработчику без запуска поисков."""
            self.assertIsNotNone(on_result)
            plan.extend(tasks)
            for index, variants in deliveries:
                self.assertLess(index, len(tasks))
                if variants is None:
                    on_result(index, None)
                else:
                    _, function, args = tasks[index]
                    with mock.patch.object(sv, '_candidates', return_value=variants):
                        on_result(index, function(field, prices, *args))
            return [None] * len(tasks)

        with mock.patch.object(sv, '_run', side_effect=deliver):
            result = sv._solve_candidates(self.field, self.costs if costs is None else costs,
                                          False, False, None, scores=scores)
        return result, scores, plan

    @staticmethod
    def method_name(task, variant=0):
        """Получает прежнее название варианта из переданного кортежа задачи."""
        title, _, (kind, param) = task
        return sv._method_name(title, kind, param, variant)

    def test_serial_releases_result_before_next_task(self):
        """Обработанные пути не остаются живыми до окончания последовательного набора задач."""
        previous, seen = [], []

        def produce(field, costs, label):
            """Создаёт отслеживаемый путь, предварительно проверяя освобождение прошлого."""
            if previous:
                self.assertIsNone(previous[-1]())
            result = TrackedMoves([[11, ud.LEFT_IVAL]])
            previous.append(weakref.ref(result))
            return result

        def consume(index, result):
            """Запоминает только индекс задачи и длину пути, не продлевая жизнь самому пути."""
            seen.append((index, len(result)))

        tasks = [('Путь', produce, (index,)) for index in range(3)]
        result = sv._run(self.field, self.costs, tasks, on_result=consume)
        self.assertEqual(result, [None] * 3)
        self.assertEqual(seen, [(2, 1), (1, 1), (0, 1)])
        self.assertTrue(all(ref() is None for ref in previous))

    def test_parallel_releases_future_and_result_before_waiting(self):
        """После обработки завершённой задачи освобождаются и Future, и его большой результат."""
        references, seen, progress = [], [], []
        pool = mock.Mock()

        def submit(*args):
            """Создаёт незавершённую задачу, сохраняя в проверке только слабую ссылку."""
            future = Future()
            references.append(weakref.ref(future))
            return future

        def completed(futures, timeout=None):
            """Завершает задачи по одной и проверяет освобождение перед следующим ожиданием."""
            pending = [weakref.ref(future) for future in futures]
            for future_ref in pending:
                future = future_ref()
                moves = TrackedMoves([[11, ud.LEFT_IVAL]])
                moves_ref = weakref.ref(moves)
                future.set_result((moves, False))
                del moves
                yield future
                del future
                self.assertIsNone(future_ref())
                self.assertIsNone(moves_ref())

        def consume(index, result):
            """Сохраняет только скалярные сведения о принятой задаче."""
            seen.append((index, len(result)))

        pool.submit.side_effect = submit
        tasks = [('Путь', worker_state, (index,)) for index in range(3)]
        with mock.patch.object(sv, 'as_completed', side_effect=completed), \
                mock.patch.object(sv, 'progress', lambda text, stage=False: progress.append(text)):
            result = sv._run(self.field, self.costs, tasks, pool, on_result=consume)
        self.assertEqual(result, [None] * 3)
        self.assertEqual(seen, [(2, 1), (1, 1), (0, 1)])
        self.assertTrue(all(ref() is None for ref in references))
        self.assertIn('готово 3 из 3', progress)

    def test_run_without_callback_keeps_original_result_order(self):
        """Предварительные поиски сохраняют прежний общий контракт _run: все ответы в порядке плана."""
        tasks = [('Метка', worker_state, (index,)) for index in range(3)]
        results = sv._run(self.field, self.costs, tasks)
        self.assertEqual([row[0] for row in results], [0, 1, 2])

    def test_timeout_keeps_already_delivered_results(self):
        """Истечение срока останавливает незавершённые задачи, сохраняя уже принятые результаты."""
        ready, waiting = Future(), Future()
        ready.set_result((7, False))
        pool = mock.Mock()
        pool.submit.side_effect = [ready, waiting]
        seen = []

        def completed(futures, timeout=None):
            """Выдаёт один результат и затем воспроизводит истечение срока ожидания остальных."""
            yield ready
            raise TimeoutError

        def consume(index, result):
            """Принимает готовую скалярную метку до остановки остальных задач."""
            seen.append((index, result))

        tasks = [('Метка', worker_state, (index,)) for index in range(2)]
        with mock.patch.object(sv, 'as_completed', side_effect=completed), \
                mock.patch.object(sv, '_stop') as stop:
            result = sv._run(self.field, self.costs, tasks, pool, on_result=consume)
        self.assertEqual(result, [None, None])
        self.assertEqual(seen, [(1, 7)])
        self.assertTrue(sv.interrupted)
        stop.assert_called_once_with(pool)

    def test_gpu_followup_after_delivery(self):
        """Второй GPU-вариант получает процесс после передачи первого ответа, пока CPU ещё занят."""
        tasks = [('Задача', worker_state, (n,)) for n in range(4)]
        for primary, cut, expected in ((self.direct, False, True), (None, False, False), (self.direct, True, False)):
            seen, submitted = [], []
            pool = mock.Mock()

            def submit(*args):
                """Готовит первую задачу сразу, а обычную выдаёт при следующем ожидании."""
                n = args[-1]
                if n == 3:
                    self.assertIn(2, seen)
                submitted.append(n)
                future = Future()
                future.index = n
                if n == 2:
                    future.set_result(((primary, 0, []), cut))
                return future

            def complete(pending, timeout=None):
                """Сначала отдаёт готовую задачу, затем оставшиеся в обычном порядке."""
                for fut in sorted(pending, key=lambda f: not f.done()):
                    if not fut.done():
                        fut.set_result(((self.direct, 0, []), False))
                    yield fut

            pool.submit.side_effect = submit
            with self.subTest(cut=cut, primary=primary), mock.patch.object(sv, 'as_completed', side_effect=complete):
                sv._run(self.field, self.costs, tasks, pool, on_result=lambda k, _: seen.append(k), gpu_pair=(2, 3))
            self.assertEqual(submitted[:2], [2, 1])
            self.assertEqual(3 in submitted, expected)
            self.assertEqual(set(seen), set(submitted))

    def test_gpu_followup_requires_cpu_work_and_time(self):
        """Повтор требует незавершённой работы CPU и запаса времени на старт новой задачи."""
        tasks = [('Задача', worker_state, (n,)) for n in range(3)]
        for cpu_finished, remaining in ((True, 30.0), (False, 0.5)):
            primary, cpu = Future(), Future()
            answer = (self.direct, 0, [])
            primary.set_result((answer, False))
            if cpu_finished:
                cpu.set_result((answer, False))
            pool = mock.Mock()
            pool.submit.side_effect = [primary, cpu]

            def complete(pending, timeout=None):
                """Сначала отдаёт GPU, затем даёт завершиться задаче CPU."""
                if primary in pending:
                    yield primary
                if cpu in pending:
                    if not cpu.done():
                        cpu.set_result((answer, False))
                    yield cpu

            with self.subTest(cpu_finished=cpu_finished, remaining=remaining), \
                    mock.patch.object(sv, 'reserve', 1.0), mock.patch.object(sv, '_time_left', return_value=remaining), \
                    mock.patch.object(sv, 'as_completed', side_effect=complete):
                self.assertEqual(sv._run(self.field, self.costs, tasks, pool, gpu_pair=(1, 2)),
                                 [answer, answer, None])
            self.assertEqual(pool.submit.call_count, 2)

    def test_gpu_followup_timeout_keeps_primary(self):
        """Если срок истёк во втором поиске, уже доставленный ответ первого остаётся у родителя."""
        tasks = [('Задача', worker_state, (n,)) for n in range(3)]
        primary, cpu, extra = Future(), Future(), Future()
        primary.set_result(((self.direct, 0, []), False))
        pool = mock.Mock()
        pool.submit.side_effect = [primary, cpu, extra]

        def complete(pending, timeout=None):
            """Возвращает первый результат, затем сообщает об истечении общего срока."""
            if primary in pending:
                yield primary
            else:
                raise TimeoutError

        found = []
        with mock.patch.object(sv, 'as_completed', side_effect=complete), mock.patch.object(sv, '_stop') as stop:
            sv._run(self.field, self.costs, tasks, pool, on_result=lambda k, result: found.append((k, result[0])),
                    gpu_pair=(1, 2))
        self.assertEqual(found, [(1, self.direct)])
        self.assertEqual(pool.submit.call_count, 3)
        stop.assert_called_once_with(pool)

    def run_overlapping_plans(self, primary, repeated, gpu, order, workers, *, pair=None, cut=(), expire=False):
        """Имитирует завершение задач в порядке order и возвращает хронологию выдач, приёмов и готовности плана."""
        count = primary + repeated
        tasks = [('Поиск', worker_state, (k,)) for k in range(count)]
        prices = np.array([0, 6, 1, 5])
        balanced = sv._balanced_prices(prices)
        futures, events = {}, []
        remaining = iter(order)
        pool = mock.Mock()

        def submit(task, until, reserve, start, func, field, fees, k):
            """Регистрирует занятие работника, проверяет его цены и исключительность доступа к GPU."""
            running = [key for key, future in futures.items() if not future.done()]
            self.assertLess(len(running), workers)
            self.assertNotIn(k, futures, 'Задача запущена дважды')
            if k in gpu:
                self.assertFalse(gpu.intersection(running), 'Два метода заняли одну видеокарту')
            np.testing.assert_array_equal(fees, prices if k < primary else balanced)
            futures[k] = Future()
            events.append(('старт', k))
            return futures[k]

        def completed(pending, timeout=None):
            """Открывает результат только уже запущенной задачи, чтобы обнаружить ожидание соседнего плана."""
            for k in remaining:
                self.assertIn(k, futures, f'К моменту завершения задача {k} ещё не запущена')
                self.assertIn(futures[k], pending)
                futures[k].set_result(((self.direct, 0, [(0, k)]), k in cut))
                yield futures[k]
            if expire:
                raise TimeoutError

        def accept(k, result):
            """Проверяет принадлежность результата задаче k и регистрирует его приём."""
            self.assertEqual(result[2], [(0, k)])
            events.append(('ответ', k))

        pool.submit.side_effect = submit
        with mock.patch.multiple(sv, workers=workers, _force=True), \
                mock.patch.object(sv, 'as_completed', side_effect=completed), mock.patch.object(sv, '_stop') as stop:
            sv._run(self.field, prices, tasks, pool, on_result=accept, gpu_pair=pair,
                    repeat=(primary, balanced, gpu), on_primary_done=lambda: events.append(('план', 0)))
        self.assertEqual(stop.call_count, int(expire))
        self.assertCountEqual([k for action, k in events if action == 'ответ'], order)
        if not expire:
            self.assertCountEqual(futures, order)
        return events

    def test_cpu_and_gpu_repeats_overlap_unfinished_primary(self):
        """CPU начинает повтор при занятом GPU; GPU начинает свой повтор, пока ещё идёт исходный CPU-поиск."""
        for pair in (None, (2, 3)):
            with self.subTest(pair=pair):
                primary = 3 if pair is None else 4
                extra = [] if pair is None else [3]
                cpu, card = primary, primary + 1
                gpu = {2, card, *extra}
                events = self.run_overlapping_plans(primary, 2, gpu, [1, 2, *extra, card, 0, cpu], 3, pair=pair)
                self.assertLess(events.index(('старт', cpu)), events.index(('ответ', 2)))
                self.assertLess(events.index(('ответ', extra[-1] if extra else 2)), events.index(('старт', card)))
                self.assertLess(events.index(('старт', card)), events.index(('ответ', 0)))
                self.assertEqual(events.count(('план', 0)), 1)
                self.assertLess(events.index(('ответ', 0)), events.index(('план', 0)))
                self.assertLess(events.index(('план', 0)), events.index(('ответ', cpu)))

    def test_free_gpu_runs_repeat_while_primary_cpu_is_queued(self):
        """Свободная карта начинает повтор, даже если исходной очереди ещё предстоит выдать задачи CPU."""
        events = self.run_overlapping_plans(3, 2, {2, 4}, [2, 1, 4, 3, 0], 2)
        self.assertLess(events.index(('старт', 4)), events.index(('старт', 0)))
        self.assertLess(events.index(('старт', 3)), events.index(('ответ', 0)))

    def test_repeat_cpu_alone_does_not_enable_optional_primary_gpu(self):
        """Занятый повтором CPU не создаёт ложного повода для второго опционального GPU исходного плана."""
        events = self.run_overlapping_plans(2, 2, {0, 1, 3}, [0, 3, 2], 2, pair=(0, 1))
        self.assertNotIn(('старт', 1), events)
        self.assertLess(events.index(('старт', 2)), events.index(('ответ', 0)))

    def test_cpu_repeat_accepted_before_timeout_of_primary(self):
        """Успешный CPU-повтор уже доставлен при остановке длинной исходной задачи общим сроком."""
        events = self.run_overlapping_plans(2, 1, set(), [1, 2], 2, expire=True)
        self.assertIn(('ответ', 2), events)
        self.assertNotIn(('ответ', 0), events)
        self.assertTrue(sv.interrupted)

    def test_primary_cut_keeps_running_repeat(self):
        """Оборванный исходный метод отдаёт свой путь, а уже занятый CPU доставляет результат повтора."""
        events = self.run_overlapping_plans(2, 1, set(), [1, 0, 2], 2, cut=(0,))
        self.assertLess(events.index(('старт', 2)), events.index(('ответ', 0)))
        self.assertLess(events.index(('ответ', 0)), events.index(('ответ', 2)))
        self.assertTrue(sv.interrupted)

    def test_missing_results_are_skipped_but_empty_order_is_valid(self):
        """Отсутствующий результат не смешивается с допустимым ответом без единого хода."""
        empty = []
        result, scores, plan = self.collect([(2, None), (1, [None]), (0, [empty])])
        name = self.method_name(plan[0])
        self.assertEqual(result, [(empty, name)])
        self.assertIs(result[0][0], empty)
        self.assertEqual(scores, [(sv._score(self.field, self.costs, empty), name)])
        result, scores, _ = self.collect([(0, None), (1, [None])])
        self.assertEqual((result, scores), ([], []))

    def test_ties_follow_plan_and_variant_order_not_completion(self):
        """При одинаковой F побеждает ранний метод и его ранний вариант, даже если они пришли позднее."""
        costs = np.zeros(4, dtype=int)
        result, scores, plan = self.collect([(2, [self.direct]), (0, [self.detour, self.direct])], costs)
        self.assertEqual(ch.check_order(self.field, costs, self.detour).placed, self.field.size-1)
        self.assertIs(result[0][0], self.detour)
        self.assertEqual(result[0][1], self.method_name(plan[0]))
        self.assertEqual(len(scores), 3)
        self.assertTrue(all(value == 1100 for value, _ in scores))

    def test_force_keeps_negative_complete_answer_and_scalar_scores(self):
        """Полный ответ с отрицательной F побеждает частичный; оценки остальных не удерживают их пути."""
        costs = np.full(4, 5000, dtype=int)
        with mock.patch.object(sv, '_force', True):
            result, scores, plan = self.collect([(2, [self.direct]), (0, [[], self.detour])], costs)
        checked = ch.check_order(self.field, costs, result[0][0])
        self.assertEqual((checked.placed, checked.cost, checked.target), (11, 5000, -3900))
        self.assertIs(result[0][0], self.direct)
        self.assertEqual(result[0][1], self.method_name(plan[2]))
        self.assertEqual(sorted(value for value, _ in scores), [-float('inf'), -13900, -3900])
        self.assertTrue(all(isinstance(value, (int, float)) and isinstance(name, str)
                            for value, name in scores))

    def test_initial_answer_keeps_priority_on_equal_score(self):
        """Потоковая обработка не отдаёт приоритет поиску при равной F с начальным готовым ответом."""
        with mock.patch.multiple(sv, workers=1), \
                mock.patch.object(sv, 'exact_search_fits', return_value=False), \
                mock.patch.object(sv, '_solve_general', return_value=(self.direct, 'Начальный ответ', 0.0)), \
                mock.patch.object(sv, '_solve_candidates', return_value=[(self.detour, 'Поиск')]), \
                mock.patch.object(sv, '_final_polish', side_effect=lambda field, costs, moves: moves):
            moves = sv.solve(self.field, np.zeros(4, dtype=int), rounds=False)
        self.assertIs(moves, self.direct)
        self.assertEqual(sv.answer_method, 'Начальный ответ')

    def test_spawn_callback_runs_in_parent_and_preserves_force(self):
        """Настоящий spawn передаёт режим -f работникам, а обработчик результатов остаётся у родителя."""
        parent_pid, seen = os.getpid(), []

        def consume(index, result):
            """Проверяет процесс вызова и сохраняет только короткий результат рабочего процесса."""
            self.assertEqual(os.getpid(), parent_pid)
            seen.append((index, result))

        tasks = [('Метка', worker_state, (index,)) for index in range(3)]
        with mock.patch.object(sv, '_force', True):
            with sv._pool(2) as pool:
                result = sv._run(self.field, self.costs, tasks, pool, on_result=consume)
        self.assertEqual(result, [None] * 3)
        self.assertEqual(sorted((index, value) for index, (value, _, _) in seen), [(0, 0), (1, 1), (2, 2)])
        self.assertTrue(all(force and pid != parent_pid for _, (_, force, pid) in seen))

    def test_methods_report_lists_all_scalar_scores(self):
        """Отчёт всех способов сохраняет строки проигравших вариантов, хотя возвращается только один путь."""
        with mock.patch.object(sys, 'path', sys.path[:]):
            methods = importlib.import_module('tools.methods')
        rows = [(10, 'Ранний'), (30, 'Лучший'), (10, 'Другой')]
        winner = [(self.direct, 'Лучший')]

        def candidates(field, costs, plan, pool, scores, gpu_pair=None):
            """Возвращает один путь и передаёт компактные сведения о каждом завершённом варианте."""
            scores.extend((value, plan[i][0]) for i, (value, _) in enumerate(rows))
            return [(self.direct, plan[1][0])]

        output = io.StringIO()
        with mock.patch.object(methods, 'run_plan', side_effect=candidates), \
                mock.patch.object(sv, '_score', side_effect=AssertionError('Повторная оценка пути не нужна')), \
                redirect_stdout(output):
            result = methods.report(self.field, self.costs, [(name, 'far', None) for _, name in rows], None)
        self.assertEqual(result, winner)
        self.assertIs(result[0][0], self.direct)
        lines = [line for line in output.getvalue().splitlines() if line.startswith('[СПОСОБЫ] F =')]
        numbered = [(value, f'#{i} {name}') for i, (value, name) in enumerate(rows, 1)]
        self.assertEqual(lines, [f'[СПОСОБЫ] F = {value}: {name}' for value, name in sorted(numbered, reverse=True)])
        self.assertIn('дали решения (3)', output.getvalue())


if __name__ == '__main__':
    unittest.main()
