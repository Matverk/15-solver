"""Потоковый выбор ответа освобождает пути и сохраняет оценки, полноту и приоритеты."""
from concurrent.futures import Future
from contextlib import redirect_stdout
import importlib
import io
import itertools
import os
import random
import sys
import time
import unittest
from unittest import mock
import weakref

import numpy as np

import checker as ch
import defines as ud
import solver as sv


class TrackedMoves(list):
    """Список ходов со слабой ссылкой для проверки освобождения результата без замеров RSS."""


def loop_path(shape, steps, rng):
    """Возвращает поле размером shape после steps случайных ходов от цели и обратный путь к ней."""
    rows, cols = shape
    cells = list(range(1, rows * cols)) + [ud.EMPTY_CELL_VALUE]
    blank, last, moves = rows * cols - 1, -1, []
    for _ in range(steps):
        y, x = divmod(blank, cols)
        options = [(blank - dy*cols - dx, d) for d, (dy, dx) in ud.intdir2blank_offset.items()
                   if 0 <= y - dy < rows and 0 <= x - dx < cols and blank - dy*cols - dx != last]
        source, direction = rng.choice(options)
        moves.append([cells[source], sv.OPPOSITE_DIR[direction]])
        cells[blank], cells[source] = cells[source], ud.EMPTY_CELL_VALUE
        blank, last = source, blank
    return np.array(cells).reshape(rows, cols), moves[::-1]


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
            with self.subTest(cut=cut, primary=primary), mock.patch.object(sv, 'as_completed', side_effect=complete), \
                    mock.patch.object(sv, '_report') as report:
                sv._run(self.field, self.costs, tasks, pool, on_result=lambda k, _: seen.append(k), gpu_pair=(2, 3))
            totals = []
            for call in report.call_args_list:
                text, *stage = call.args
                if stage:
                    totals.append(int(text.split('(')[1].split()[0]))
                else:
                    self.assertEqual(int(text.split(' из ')[1]), totals[-1])
            self.assertEqual(totals, [3, 4] if expected else [3])
            self.assertEqual(submitted[:2], [2, 1])
            self.assertEqual(3 in submitted, expected)
            self.assertEqual(set(seen), set(submitted))

    def test_gpu_followup_requires_cpu_work_and_time(self):
        """Повтор требует незавершённой работы CPU и запаса времени на старт новой задачи. При pair_always работа CPU
        не нужна, а запас времени - нужен."""
        tasks = [('Задача', worker_state, (n,)) for n in range(3)]
        for cpu_finished, remaining, always, follows in ((True, 30.0, False, False), (False, 0.5, False, False),
                                                         (True, 30.0, True, True), (True, 0.5, True, False)):
            primary, cpu, extra = Future(), Future(), Future()
            answer = (self.direct, 0, [])
            primary.set_result((answer, False))
            if cpu_finished:
                cpu.set_result((answer, False))
            pool = mock.Mock()
            pool.submit.side_effect = [primary, cpu, extra]

            def complete(pending, timeout=None):
                """Сначала отдаёт GPU, затем даёт завершиться задаче CPU и второму варианту пары."""
                for future in (primary, cpu, extra):
                    if future in pending:
                        if not future.done():
                            future.set_result((answer, False))
                        yield future

            with self.subTest(cpu_finished=cpu_finished, remaining=remaining, always=always), \
                    mock.patch.object(sv, 'reserve', 1.0), mock.patch.object(sv, '_time_left', return_value=remaining), \
                    mock.patch.object(sv, 'as_completed', side_effect=complete):
                self.assertEqual(sv._run(self.field, self.costs, tasks, pool, gpu_pair=(1, 2), pair_always=always),
                                 [answer, answer, answer if follows else None])
            self.assertEqual(pool.submit.call_count, 3 if follows else 2)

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
                mock.patch.object(sv, '_final_polish', side_effect=lambda field, costs, moves, stages: moves):
            moves = sv.solve(self.field, np.zeros(4, dtype=int), rounds=False)
        self.assertIs(moves, self.direct)
        self.assertEqual(sv.answer_method, 'Начальный ответ')

    def test_keep_returns_best_paths_and_releases_the_rest(self):
        """При keep=2 возвращаются два лучших разных пути по F и порядку плана, остальные освобождаются сразу.
        Повторы и слишком длинные пути не занимают чужих мест при любом порядке завершения задач."""
        longer = self.detour + [[11, ud.RIGHT_IVAL], [11, ud.LEFT_IVAL]]
        plan = [(name, 'finish', None) for name in ('Длинный', 'Короткий', 'Средний', 'Такой же', 'Без ходов')]
        references = {}

        def deliver(order):
            """Подаёт пути задач order в этом порядке и проверяет, какие из них остались живы."""
            def run(field, costs, tasks, pool=None, on_result=None):
                for k in order:
                    path = TrackedMoves([longer, self.direct, self.detour, self.direct, []][k])
                    references[k] = weakref.ref(path)
                    on_result(k, (path, 0, [(0, sv._score(field, costs, path))]))
                    del path
            return run

        for order in itertools.permutations(range(4)):
            with self.subTest(order=order), mock.patch.object(sv, '_run', side_effect=deliver(order)):
                found = sv._run_candidate_plan(self.field, self.costs, plan, None, short_winner=True, keep=2)
                self.assertEqual(found, [(self.direct, 'Короткий'), (self.detour, 'Средний')])
                self.assertEqual([k for k in range(4) if references[k]() is None], [0, 3])
        # F длинного пути выше, чем у пути без ходов, но место ему не достаётся, даже если он получен последним
        for order in itertools.permutations((1, 2, 4)):
            with self.subTest(order=order), mock.patch.object(sv, 'FINALISTS_MAX_MOVES', 2), \
                    mock.patch.object(sv, '_run', side_effect=deliver(order)):
                found = sv._run_candidate_plan(self.field, self.costs, plan, None, short_winner=True, keep=2)
                self.assertEqual(found, [(self.direct, 'Короткий'), ([], 'Без ходов')])
        # Слишком длинным может остаться только победитель
        with mock.patch.object(sv, 'FINALISTS_MAX_MOVES', 2), \
                mock.patch.object(sv, '_run', side_effect=deliver((0, 2))):
            found = sv._run_candidate_plan(self.field, self.costs, plan, None, short_winner=True, keep=4)
            self.assertEqual(found, [(self.detour, 'Средний')])

    def test_finalists_are_full_close_different_and_limited(self):
        """На общую доводку попадают разные полные пути с близкой ценой, не больше числа процессов."""
        field, best = loop_path((4, 5), 100, random.Random(3))
        back = [best[0][0], sv.OPPOSITE_DIR[best[0][1]]]

        def with_loops(n):
            """Возвращает тот же путь с n лишними парами ходов в начале."""
            return [best[0], back] * n + best

        near, far, partial = with_loops(1), with_loops(2), best[:-1]
        units = np.ones(4, dtype=int)
        found = [(best, 'Лучший'), (best[:], 'Повтор'), (near, 'Близкий'), (far, 'Далёкий'), (partial, 'Неполный')]

        def names(**state):
            """Возвращает названия отобранных путей при настройках решателя state."""
            with mock.patch.multiple(sv, _force=True, **{'workers': 8, 'FINALISTS_GAP': 0.02, **state}):
                return [name for _, name in sv._finalists(field, units, best, 'Лучший', found)]

        self.assertEqual(names(), ['Лучший', 'Близкий'])
        self.assertEqual(names(FINALISTS_GAP=0.04), ['Лучший', 'Близкий', 'Далёкий'])
        self.assertEqual(names(FINALISTS_GAP=0.04, workers=2), ['Лучший', 'Близкий'])
        self.assertEqual(names(FINALISTS_MAX_MOVES=len(best)), ['Лучший'])
        self.assertEqual(names(FINALISTS_MAX_MOVES=len(best) - 1), [])
        # В обычном режиме отбираются и частичные пути: близость считается по недобору до наибольшей F.
        # У второго пути та же расстановка и два лишних хода
        pair = [(partial, 'Частичный'), (near[:-1], 'Близкий')]
        with mock.patch.multiple(sv, _force=False, workers=8):
            lost = ud.TILE_REWARD * (field.size - 1) - sv._score(field, units, partial)
            self.assertGreater(lost, len(partial))
            for gap, expected in ((2.5 / lost, ['Частичный', 'Близкий']), (1.5 / lost, ['Частичный'])):
                with self.subTest(gap=gap), mock.patch.object(sv, 'FINALISTS_GAP', gap):
                    self.assertEqual([name for _, name in sv._finalists(field, units, *pair[0], pair)], expected)
        for left, expected in ((sv.FINALISTS_MIN_SECONDS + 5, ['Лучший', 'Близкий']), (sv.FINALISTS_MIN_SECONDS, [])):
            with self.subTest(left=left):
                self.assertEqual(names(deadline=time.monotonic() + left, reserve=2.0), expected)
        with mock.patch.object(sv, '_force', True):
            self.assertEqual(sv._finalists(field, units, partial, 'Неполный', found), [])

    def test_price_groups_keep_their_own_places(self):
        """Пути повторов в исходных ценах не вытесняют пути рабочего плана: у каждой группы до keep мест,
        а их короткие названия кончаются ORIGINAL_PRICES_SUFFIX."""
        longer = self.detour + [[11, ud.RIGHT_IVAL], [11, ud.LEFT_IVAL]]
        plan = [('Луч', 'original', ('begin', ('beam', {}))), ('Дальние', 'original', ('far', None)),
                ('Луч', 'begin', ('beam', {})), ('Дальние', 'far', None)]
        paths = [self.direct, self.detour, longer, longer + [[11, ud.RIGHT_IVAL], [11, ud.LEFT_IVAL]]]
        values = [0, -1, -5, -6]
        suffix = sv.ORIGINAL_PRICES_SUFFIX

        def deliver(order):
            """Подаёт пути задач в порядке order с заданными F."""
            def run(field, costs, tasks, pool=None, on_result=None):
                for k in order:
                    on_result(k, (paths[k], 0, [(0, values[k])]))
            return run

        for order in itertools.permutations(range(4)):
            with self.subTest(order=order), mock.patch.object(sv, '_run', side_effect=deliver(order)):
                found = sv._run_candidate_plan(self.field, self.costs, plan, None, short_winner=True, keep=1)
                self.assertEqual(found, [(self.direct, 'Луч' + suffix), (longer, 'Луч')])
                found = sv._run_candidate_plan(self.field, self.costs, plan, None, short_winner=True, keep=2)
                self.assertEqual([name for _, name in found], ['Луч' + suffix, 'Дальние' + suffix, 'Луч', 'Дальние'])

    def test_finalists_threshold_counts_inside_each_price_group(self):
        """Порог близости считается от лучшего пути своей группы цен, лучшие пути групп доводятся первыми."""
        field, best = loop_path((4, 5), 100, random.Random(3))
        back = [best[0][0], sv.OPPOSITE_DIR[best[0][1]]]

        def with_loops(n):
            """Возвращает тот же путь с n лишними парами ходов в начале."""
            return [best[0], back] * n + best

        units = np.ones(4, dtype=int)
        suffix = sv.ORIGINAL_PRICES_SUFFIX
        # Пути рабочего плана далеко позади лучшего пути в исходных ценах, но близки друг к другу
        found = [(best, 'Исходный' + suffix), (with_loops(2), 'Далёкий' + suffix), (with_loops(20), 'Средний'),
                 (with_loops(21), 'Средний близкий'), (with_loops(23), 'Средний далёкий')]
        with mock.patch.multiple(sv, _force=True, workers=8, FINALISTS_GAP=0.02):
            lost = ud.TILE_REWARD * (field.size - 1) - sv._score(field, units, best)
            self.assertLess(2, 0.02 * (lost + 40))
            self.assertLess(0.02 * lost, 4)
            names = [name for _, name in sv._finalists(field, units, best, 'Исходный' + suffix, found)]
            self.assertEqual(names, ['Исходный' + suffix, 'Средний', 'Средний близкий'])
            with mock.patch.object(sv, 'workers', 2):
                names = [name for _, name in sv._finalists(field, units, best, 'Исходный' + suffix, found)]
                self.assertEqual(names, ['Исходный' + suffix, 'Средний'])
        # Без повторов в исходных ценах отбор прежний: все пути - одна группа
        plain = [(moves, name.replace(suffix, '')) for moves, name in found]
        with mock.patch.multiple(sv, _force=True, workers=8, FINALISTS_GAP=0.02):
            self.assertEqual([name for _, name in sv._finalists(field, units, best, 'Исходный', plain)], ['Исходный'])

    def test_polished_finalist_is_chosen_by_final_score(self):
        """Побеждает лучший после доводки, при равной F - более ранний. Отказ пула или первого пути отменяет выбор."""
        paths = [(self.detour, 'Первый'), (self.direct, 'Второй'), (self.direct, 'Третий')]
        first, second, third = ((moves, name, [name]) for moves, name in paths)
        for results, expected in (([first, second, third], second), ([first, None, third], third),
                                  ([first, None, None], first), ([None, second, third], None),
                                  (RuntimeError('Пул закрыт'), None)):
            effect = {'side_effect': results} if isinstance(results, Exception) else {'return_value': results}
            with self.subTest(results=results), mock.patch.object(sv, '_run', **effect) as run:
                self.assertIs(sv._polish_finalists(self.field, self.costs, paths, 'пул'), expected)
                tasks = run.call_args.args[2]
                self.assertEqual([(func, args) for _, func, args in tasks],
                                 [(sv._finish_path, path) for path in paths])
                self.assertEqual(run.call_args.args[3], 'пул')

    def test_solve_takes_finalist_without_repeating_its_stages(self):
        """Доведённый в процессе путь не доводится второй раз. Если общей доводки нет, этапы идут в основном процессе."""
        field, moves = loop_path((5, 6), 60, random.Random(5))
        back = [moves[0][0], sv.OPPOSITE_DIR[moves[0][1]]]
        other = [moves[0], back] + moves
        units = np.ones(4, dtype=int)
        found = [(moves, 'Первый'), (other, 'Второй')]
        for polished, force in itertools.product(((moves, 'Второй', [sv.STAGE_REBUILD]), None), (True, False)):
            with self.subTest(polished=polished is not None, force=force), \
                    mock.patch.object(sv, '_pool'), mock.patch.object(sv, '_solve_general',
                                                                      return_value=(other, 'Сборка', 0.0)), \
                    mock.patch.object(sv, '_solve_candidates', side_effect=lambda *a, **k: found[:]) as search, \
                    mock.patch.object(sv, '_polish_finalists', return_value=polished) as finalists, \
                    mock.patch.object(sv, 'FINALISTS_GAP', 0.5), \
                    mock.patch.object(sv, '_polish_answer', side_effect=lambda f, c, m, name, *a: (m, name)) as polish, \
                    mock.patch.object(sv, '_finish_answer', side_effect=lambda f, c, m, *a: m) as finish:
                self.assertEqual(sv.solve(field, units, force=force), moves)
                self.assertEqual(search.call_args.kwargs['keep'], sv.workers)
                finalists.assert_called_once()
                self.assertEqual(polish.call_count, polished is None)
                self.assertEqual(finish.call_count, polished is None)
                self.assertEqual(sv.answer_method, 'Второй' if polished else 'Первый')
                self.assertEqual(sv.answer_improvements, (sv.STAGE_REBUILD,) if polished else ())
        for options in ({'workers': 1}, {'workers': 1, 'force': False}, {'rounds': False}):
            with self.subTest(**options), mock.patch.object(sv, 'workers', options.pop('workers', 2)), \
                    mock.patch.object(sv, '_pool'), mock.patch.object(sv, '_solve_general',
                                                                      return_value=(other, 'Сборка', 0.0)), \
                    mock.patch.object(sv, '_solve_candidates', side_effect=lambda *a, **k: found[:1]) as search, \
                    mock.patch.object(sv, '_polish_finalists') as finalists:
                sv.solve(field, units, **{'force': True, **options})
                self.assertNotIn('keep', search.call_args.kwargs)
                finalists.assert_not_called()

    def test_normal_mode_finishes_partial_and_unsolvable_fields(self):
        """Обычный режим доводит в процессе частичный путь, в том числе на нерешаемом поле, как в основном процессе.
        Этапы полной сборки там не запускаются."""
        field, moves = loop_path((5, 6), 200, random.Random(8))
        swapped = field.copy()
        swapped[(field == 1) | (field == 2)] = field[(field == 1) | (field == 2)][::-1]
        self.assertFalse(ch.is_solvable(swapped))
        numbers = {1: 2, 2: 1}
        costs = np.array([2, 3, 7, 5])
        for start, path in ((field, moves[:-30]), (swapped, [[numbers.get(t, t), d] for t, d in moves])):
            with self.subTest(solvable=ch.is_solvable(start)), mock.patch.multiple(sv, _force=False, deadline=None):
                before = ch.check_order(start, costs, path)
                self.assertLess(before.placed, start.size - 1)
                with mock.patch.object(sv, '_polish_full_answer', wraps=sv._polish_full_answer) as full:
                    expected = sv._finish_path(start, costs, path, 'Метод')
                self.assertEqual(full.called, ch.is_solvable(start))
                with sv._pool(2) as pool:
                    result = sv._polish_finalists(start, costs, [(path, 'Метод'), (path[:], 'Второй')], pool)
                self.assertEqual(result, expected)
                self.assertGreater(ch.check_order(start, costs, result[0]).target, before.target)

    def test_spawned_worker_finishes_path_like_parent(self):
        """Рабочий процесс доводит путь теми же этапами -f, что и основной: ходы и повысившие F этапы совпадают."""
        field, moves = loop_path((5, 6), 200, random.Random(8))
        costs = np.array([2, 3, 7, 5])
        with mock.patch.object(sv, '_force', True):
            expected = sv._finish_path(field, costs, moves, 'Метод')
            with sv._pool(2) as pool:
                result = sv._polish_finalists(field, costs, [(moves, 'Метод'), (moves[:], 'Второй')], pool)
        self.assertEqual(result, expected)
        before, after = (ch.check_order(field, costs, path) for path in (moves, result[0]))
        self.assertEqual(after.placed, field.size - 1)
        self.assertLess(after.cost, before.cost)
        self.assertTrue(result[2])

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
