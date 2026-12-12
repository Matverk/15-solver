"""Проверки шкалы F, дедлайна, расписания разных ПК и сохранности проверенных ORDER."""
from argparse import Namespace
from contextlib import redirect_stdout
from datetime import datetime, timedelta
import io
import itertools
import json
from math import log
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import time
import unittest
from unittest import mock

import numpy as np
from main import writeout_result
from tools.exam.__main__ import seconds_until_endclock
from tools.exam.calibration import CALIBRATION_SECONDS, STAGES, calibrate, watched
from tools.exam.common import CASES, INPUTS, ROOT, SHORT, VERSION, describe, solver_args, solver_digest, write_json
from tools.exam.model import MachineModel, Prediction
from tools.exam.planning import Choice, allocate, load_models, make_schedule, plan_exam, print_plan_table
from tools.exam.results import attempt_path, collect
from tools.measure import validate_answer


def profile(name='ПК', backend='cpu'):
    """Создаёт профиль с контролируемой ценой решения для всех настоящих калибровочных полей."""
    cases = {k: describe(p) for k, p in CASES.items()}
    rows = []
    for stage, _, tasks in STAGES:
        for key, limit in tasks:
            b = cases[key]
            placed = b['rows'] * b['cols'] - 1
            gap = {'warmup': 5, 'short': 1000, 'medium': 800, 'long': 500}[stage]
            cost = b['lower_cost'] + gap
            rows.append(dict(case=key, limit=limit, stage=stage, status='ok', full=True, placed=placed,
                             F=100 * placed - cost, cost=cost, verified_s=float(limit), wall_s=float(limit)))
    return dict(version=VERSION, complete=True, solver=solver_digest(), commit='тест', name=name, host=name,
                settings=dict(backend=backend, workers=2, device=None), cases=cases, runs=rows)


class ExamModelTests(unittest.TestCase):
    """Проверки переноса измерений, пропусков и сравнения наборов попыток."""

    def test_plan_table_widths(self):
        """Разделители совпадают в заголовке и обеих группах строк даже при длинных именах и F. После имени поля
        стоит его размер, и у выполняющейся попытки тоже."""
        with redirect_stdout(io.StringIO()) as output:
            print_plan_table({}, [], {})
        header = output.getvalue().splitlines()[0].split(' | ')
        self.assertEqual(list(map(len, header)), [9, 20, 7, 4, 12, 18, 10, 7])

        host, field = 'Лабораторный ПК', 'длинное имя исходного поля.txt'
        gain = -1234567890123
        first = dict(host='GPU', field=field, position=1, limit=1140, wall_s=640,
                     finish_s=640, gain=gain, expected_f=gain, kind='first')
        explore = dict(first, field='b.txt', position=2, finish_s=1280, gain=None, expected_f=None, kind='explore')
        with redirect_stdout(io.StringIO()) as output:
            print_plan_table({host: ('a.txt', 30)}, [first, explore],
                             {'a.txt': dict(rows=12, cols=12), 'b.txt': dict(rows=8, cols=9),
                              field: dict(rows=100, cols=90)})
        lines = [line.split(' | ') for line in output.getvalue().splitlines()]
        for line in lines:
            self.assertEqual(list(map(len, line)), [len(host), len(field + ' (100x90)'), 7, 4, 12, 18, len(str(gain)),
                                                    len('неизмеренный лимит')])
        self.assertEqual(lines[1][0].strip(), host)
        self.assertEqual([line[1].strip() for line in lines[1:]],
                         ['a.txt (12x12)', field + ' (100x90)', 'b.txt (8x9)'])
        self.assertEqual(lines[2][6].strip(), str(gain))
        self.assertEqual((lines[3][4].strip(), lines[3][6].strip()), ('окно 640', 'неизвестна'))

    def test_local_endclock(self):
        """Местный срок учитывает секунды, конец суток и общий час, прошедший срок даёт ноль."""
        for now, end, expected in (
                (datetime(2026, 12, 31, 14), '16:30', 3600),
                (datetime(2026, 12, 31, 15, 30), '16:30', 3600),
                (datetime(2026, 12, 31, 16, 12, 34, 500000), '16:30', 1045),
                (datetime(2026, 12, 31, 16, 30), '16:30', 0),
                (datetime(2026, 12, 31, 16, 31), '16:30', 0),
                (datetime(2026, 12, 31, 23), '00:15', 3600),
                (datetime(2026, 12, 31, 23, 50), '00:10', 1200),
                (datetime(2027, 1, 1, 0, 5), '23:55', 0),
                (datetime(2027, 1, 1, 1, 15), '23:55', 0)):
            with self.subTest(now=now, end=end):
                self.assertEqual(seconds_until_endclock(end, now), expected)
        for invalid in ('24:00', '12:60', '9:05', '09:5', '12:00:30', '１２:００'):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, '--endclock'):
                seconds_until_endclock(invalid, datetime(2026, 12, 31))

    def test_held_out_layout_with_all_tariffs(self):
        """Варианты цен одной расстановки должны оставаться в одной части выборки."""
        training = {describe(p)['layout'] for p in CASES.values()}
        for key in ('split22', 'dense64', 'patch100_02'):
            self.assertNotIn(describe(INPUTS / (key + '.txt'))['layout'], training)
        with tempfile.TemporaryDirectory() as tmp:
            field = np.array([[1, 2], [-1, 3]])
            path = Path(tmp) / 'field.txt'
            writeout_result(path, 0, field, [1, 1, 1, 1], [])
            a = describe(path)
            writeout_result(path, 0, field, [0, 0, 7, 0], [])
            b = describe(path)
            self.assertEqual(a['layout'], b['layout'])
            self.assertNotEqual(a['id'], b['id'])
            self.assertEqual((b['lower_cost'], b['upper_f']), (7, 293))

    def test_censored_short_still_has_long_verified_answer(self):
        """Отсечённый короткий поиск не имеет F, но на том же поле мог успеть длинный."""
        p = profile()
        row = next(r for r in p['runs'] if r['case'] == 'dense100' and r['stage'] == 'short')
        row.update(status='timeout', wall_s=120)
        del row['F'], row['verified_s']
        predictions = MachineModel(p).predict(p['cases']['dense100'])
        self.assertFalse(any(r.short for r in predictions))
        self.assertIn(1140, [r.limit for r in predictions])

    def test_fraction_uses_short_score_once_and_no_linear_extrapolation(self):
        """Половина разрыва от короткого результата не начисляется повторно поверх длинного."""
        m = MachineModel(profile())
        b = m.cases['dense48']
        base = b['upper_f'] - 200
        predictions = {r.limit: r for r in m.predict(b, known_short=base)}
        self.assertEqual(predictions[1140].score, base + 100)
        self.assertEqual(predictions[240].score, base + 40)
        self.assertTrue(all(p.seconds >= p.limit for p in predictions.values()))
        self.assertEqual(set(predictions), {60, 240, 1140})
        near = dict(b, id='новое', upper_f=b['upper_f'] * 2, lower_cost=2 * b['lower_cost'],
                    costs=[c * 2 for c in b['costs']], vertical_sum=b['vertical_sum'] * 2,
                    horizontal_sum=b['horizontal_sum'] * 2)
        self.assertEqual(m.predict(near)[0].score, 2 * (b['upper_f'] - 1000))

    def test_limit_beyond_measured_follows_power_curve(self):
        """За самым длинным измеренным лимитом остаток разрыва убывает как степень времени с показателем по
        короткому и длинному замерам, а запуск помещается в окно ПК. Опора, закончившая раньше, его не даёт."""
        p = profile()
        m = MachineModel(p)
        b = m.cases['dense48']
        measured = {r.limit: r for r in m.predict(b)}
        self.assertFalse(any(r.beyond for r in measured.values()))
        found = [r for r in m.predict(b, windows=(3500, 1750, 1000)) if r.beyond]
        self.assertEqual([(r.limit, r.seconds) for r in found], [(3414, 3500), (1707, 1750)])
        alpha = log(500 / 1000) / log(60 / 1140)
        for r in found:
            self.assertEqual(r.score, b['upper_f'] - 1000 + round(1000 * (1 - (60 / r.limit) ** alpha)))
        self.assertTrue(measured[1140].score < found[1].score < found[0].score < b['upper_f'])
        for row in p['runs']:
            if row['case'] == 'dense48' and row['stage'] == 'long':
                row.update(verified_s=600.0, wall_s=600.0)
        self.assertFalse(any(r.beyond for r in MachineModel(p).predict(b, windows=(3500,))))

    def test_spare_time_goes_to_longer_limit(self):
        """Короткий запуск рядом не даёт длинному занять окно «весь остаток» целиком, но остаток ПК всё равно
        уходит длинному запуску, а не простаивает. Повтор не берёт продолжение кривой короче прошлой попытки."""
        m = MachineModel(profile())
        boards = {k: m.cases[k] for k in ('small4', 'dense48')}
        rows, _ = make_schedule(boards, {'ПК': m}, {}, {k: {} for k in boards}, {}, 3500, False, direct=True)
        self.assertEqual(sorted(r['field'] for r in rows), ['dense48', 'small4'])
        dense, = [r for r in rows if r['field'] == 'dense48']
        self.assertTrue(dense['beyond'])
        self.assertTrue(3490 <= max(r['finish_s'] for r in rows) <= 3500)
        # После длинной попытки на этом ПК более короткое продолжение кривой ему не предлагается
        actual = dense['expected_f'] - 1000
        rows, _ = make_schedule({'dense48': boards['dense48']}, {'ПК': m}, {'dense48': dict(F=actual, optimal=False)},
                                {'dense48': {('ПК', dense['limit']): actual}}, {}, 2000, False)
        self.assertTrue(rows)
        self.assertFalse(any(r['beyond'] for r in rows))

    def test_knapsack_matches_exhaustive_and_preserves_gpu_for_its_gain(self):
        """На двух ПК выбор проверяется полным перебором, в том числе для отрицательных F."""
        groups = []
        for field, seconds, scores in [('плотное', 6, (-800, -300)), ('разреженное', 6, (500, 500)),
                                       ('малое', 4, (30, 31)), ('тонкое', 4, (25, 25))]:
            groups.append([Choice(h, field, Prediction(5, seconds, f, '', True), f, True, h == 'RTX')
                           for h, f in zip(('CPU', 'RTX'), scores)])
        for optional in (False, True):
            choices, truncated = allocate(groups, {'CPU': 0, 'RTX': 0}, 10, optional)
            self.assertFalse(truncated)
            possible = []
            for case in itertools.product(*[[None, *g] for g in groups]):
                picks = [p for p in case if p is not None]
                if all(sum(p.prediction.seconds for p in picks if p.host == h) <= 10 for h in ('CPU', 'RTX')):
                    possible.append((len(picks) if not optional else 0, sum(p.gain for p in picks)))
            self.assertEqual((len(choices) if not optional else 0, sum(p.gain for p in choices)), max(possible))
            if not optional:
                self.assertEqual(next(o.host for o in choices if o.field == 'плотное'), 'RTX')
                self.assertEqual(next(o.host for o in choices if o.field == 'разреженное'), 'CPU')

    def test_busy_optimal_negative_and_optional_skip(self):
        """Занятые поля защищены, граница снимает повторы, условие пропуска зависит от режима."""
        m = MachineModel(profile())
        boards = {k: m.cases[k] for k in ('small4', 'dense48', 'dense100')}
        models = {'CPU': m, 'RTX': MachineModel(profile('RTX', 'cuda'))}
        best = {'small4': {'F': boards['small4']['upper_f'], 'optimal': True}}
        hist = {k: {} for k in boards}
        active = {'RTX': ('dense48', 80)}
        rows, _ = make_schedule(boards, models, best, hist, active, 200, False)
        self.assertEqual([r['field'] for r in rows], ['dense100'])
        self.assertEqual(rows[0]['host'], 'CPU')
        self.assertLess(rows[0]['expected_f'], 0)
        self.assertEqual(make_schedule(boards, models, best, hist, active, 200, True)[0], [])

    def test_direct_first_answer_takes_profitable_limit(self):
        """С --direct первый ответ сразу берёт выгодный лимит, а без него - самый быстрый; покрытие всех полей
        по-прежнему важнее суммы F."""
        m = MachineModel(profile())
        boards = {k: m.cases[k] for k in ('dense48', 'dense100')}
        one = {'dense48': boards['dense48']}
        rows, _ = make_schedule(one, {'ПК': m}, {}, {'dense48': {}}, {}, 1600, False)
        self.assertEqual([(r['kind'], r['limit']) for r in rows], [('first', 60)])
        rows, _ = make_schedule(one, {'ПК': m}, {}, {'dense48': {}}, {}, 1600, False, direct=True)
        # Опора dense48 шла до предела 1140 с, поэтому выгоднее лимит длиннее измеренного на всё окно
        self.assertEqual([(r['kind'], r['beyond']) for r in rows], [('first', True)])
        self.assertTrue(1140 < rows[0]['limit'] and rows[0]['finish_s'] <= 1600)
        # Два длинных запуска не помещаются: оба поля получают ответ, один из них - длинный
        rows, _ = make_schedule(boards, {'ПК': m}, {}, {k: {} for k in boards}, {}, 1300, False, direct=True)
        self.assertEqual(sorted(r['field'] for r in rows), ['dense100', 'dense48'])
        self.assertEqual({r['kind'] for r in rows}, {'first'})
        self.assertGreaterEqual(max(r['limit'] for r in rows), 1140)

    def test_negative_incumbent_can_win_and_explore_is_unpriced(self):
        """Отрицательный ответ при положительной U допускает измеренный выигрыш или неизвестный хвост."""
        m = MachineModel(profile())
        b = m.cases['dense48']
        hist = {'x': {('ПК', 60): -100}}
        best = {'x': dict(F=-100, optimal=False)}
        rows, _ = make_schedule({'x': b}, {'ПК': m}, best, hist, {}, 1600, True)
        self.assertGreater(rows[0]['limit'], 1140)
        self.assertEqual(rows[0]['gain'], rows[0]['expected_f'])
        hist['x'].update({('ПК', 240): 120, ('ПК', 1140): 160})
        best['x']['F'] = 160
        # Хвосту хватает 1150 с, а продолжению кривой за 1140 с нужно не меньше 1170 с
        rows, _ = make_schedule({'x': b}, {'ПК': m}, best, hist, {}, 1160, False)
        self.assertEqual((rows[0]['kind'], rows[0]['gain'], rows[0]['expected_f']), ('explore', None, None))
        self.assertEqual(rows[0]['finish_s'], 1160)

    def test_short_on_cpu_updates_the_gpu_forecast(self):
        """Реальный короткий ответ уточняет сложность поля на обоих ПК, сохраняя разницу профилей."""
        cpu, gpu = profile('CPU'), profile('RTX', 'cuda')
        b = cpu['cases']['dense48']
        for row in gpu['runs']:
            if row['case'] == 'dense48' and row['stage'] in ('short', 'long'):
                gap = 800 if row['stage'] == 'short' else 200
                row.update(F=b['upper_f'] - gap, cost=b['lower_cost'] + gap)
        actual = b['upper_f'] - 400
        models = {'CPU': MachineModel(cpu), 'RTX': MachineModel(gpu)}
        rows, _ = make_schedule({'x': b}, models, {'x': dict(F=actual, optimal=False)},
                                {'x': {('CPU', 60): actual}}, {}, 1200, False)
        # На 1140 с прибавка 350, в 1200 с помещается лимит 1170 с и ещё 1 F по кривой RTX
        self.assertEqual((rows[0]['host'], rows[0]['limit'], rows[0]['gain']), ('RTX', 1170, 351))

    def test_optimal_anchor_has_no_measured_fraction(self):
        """Нулевой разрыв у калибровочного поля не обещает весь разрыв на внешнем поле."""
        p = profile()
        for row in p['runs']:
            b = p['cases'][row['case']]
            row.update(F=b['upper_f'], cost=b['lower_cost'])
        model = MachineModel(p)
        other = dict(model.cases['dense48'], id='другая расстановка')
        actual = other['upper_f'] - 100
        self.assertTrue(all(pred.score == actual for pred in model.predict(other, known_short=actual)))

    def test_censored_first_precedes_a_measured_repeat(self):
        """При обязательной сдаче сохраняется шанс получить недостающий ORDER на медленном ПК."""
        p = profile()
        for row in p['runs']:
            if row['case'] == 'dense48':
                row.update(status='timeout', window_s=row['limit'] + 10, wall_s=row['limit'] + 10)
        m = MachineModel(p)
        boards = {key: m.cases[key] for key in ('dense48', 'dense100')}
        short = boards['dense100']['upper_f'] - 2000
        rows, _ = make_schedule(boards, {'ПК': m}, {'dense100': dict(F=short, optimal=False)},
                                {'dense48': {}, 'dense100': {('ПК', 90): short}}, {}, 1200, False)
        self.assertEqual([(r['field'], r['kind']) for r in rows], [('dense48', 'first_window')])

    def test_dense_gpu_gain_and_sparse_cpu_tie(self):
        """По двум полным профилям GPU получает поле со своим выигрышем, CPU получает равноценное поле."""
        cpu, gpu = profile('CPU'), profile('RTX', 'cuda')
        row = next(r for r in cpu['runs'] if r['case'] == 'dense48' and r['stage'] == 'short')
        row['F'] -= 40_000
        row['cost'] += 40_000
        boards = {key: cpu['cases'][key] for key in ('dense48', 'cross72')}
        models = {'CPU': MachineModel(cpu), 'RTX': MachineModel(gpu)}
        rows, _ = make_schedule(boards, models, {}, {k: {} for k in boards}, {}, 90, False)
        self.assertEqual({r['host']: r['field'] for r in rows}, {'CPU': 'cross72', 'RTX': 'dense48'})

    def test_compare_limits_on_the_same_anchors(self):
        """Отсутствующая средняя точка второго аналога не превращает длинный запуск первого в проигрыш."""
        case = describe(CASES['dense48'])
        upper = case['upper_f']
        rows = []
        for key, points in [('a', [(60, 1000), (240, 400), (1140, 200)]),
                            ('b', [(60, 1000), (1140, 950)])]:
            for limit, gap in points:
                rows.append(dict(case=key, limit=limit, stage={60: 'short', 240: 'medium', 1140: 'long'}[limit],
                                 status='ok', F=upper - gap, wall_s=limit, verified_s=limit))
        model = MachineModel({'cases': {'a': case, 'b': dict(case, id='b')}, 'runs': rows})
        target = dict(case, id='другое поле')
        predicted = {r.limit: r for r in model.predict(target)}
        self.assertEqual((predicted[240].score, predicted[1140].score), (upper - 400, upper - 200))
        self.assertEqual(predicted[240].anchors, predicted[1140].anchors)
        model.runs['a', 1140]['F'] = upper - 600
        self.assertLess(model.predict(target)[-1].score, predicted[240].score)


class ExamMemoryTests(unittest.TestCase):
    """Оценка видеопамяти поисков на видеокарте и отбор ПК, которым её хватает."""

    def test_formula_matches_gpubeam_allocation(self):
        """beam_bytes совпадает с суммой массивов, которые выделяет gpubeam.Beam (симулятор CUDA, в отдельном
        процессе: режим симулятора задаётся до импорта numba), а повторённые числа - с gpubeam."""
        script = r'''
import json, os, sys
import numpy as np
try:
    import gpubeam
except ImportError:
    print(json.dumps(None)); sys.exit()
import checker, defines, solver
from tools.exam import vram

class Stop(Exception):
    pass

def allocated(obj):
    seen, size = set(), 0
    def walk(v):
        nonlocal size
        if isinstance(v, np.ndarray):
            while isinstance(v.base, np.ndarray):
                v = v.base
            if id(v) not in seen:
                seen.add(id(v))
                size += v.nbytes
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x)
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)
    walk(vars(obj))
    return size

class Probe(gpubeam.Beam):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        raise Stop(allocated(self), self.width)

gpubeam.Beam = Probe
solver.GPU_BEAM = True
same = [getattr(vram, k) == getattr(gpubeam, k) for k in ('NSI', 'NWI', 'NCI', 'INFO', 'PRM', 'MEMO_BITS',
                                                         'ZONE_SEGMENT', 'ZONE_BINS', 'RANGE_BLOCKS')]
same.append(vram.MAX_LINE == gpubeam.MAXLINE)
rng = np.random.default_rng(5)
found = []
for rows, cols, width, spread in ((12, 12, 5000, 64), (9, 23, 4100, 0), (20, 20, 9000, 32)):
    while True:
        perm = rng.permutation(rows * cols)
        field = np.where(perm == 0, defines.EMPTY_CELL_VALUE, perm).reshape(rows, cols)
        if checker.is_solvable(field):
            break
    try:
        solver.beam(solver.Board(field, np.ones(4, np.int64)), states=width * (2 * solver._manhattan(field) + 10),
                    max_width=width, even=True, spread=spread, gpu=True)
    except Stop as stop:
        real, used = stop.args
        zones = -(-rows // solver.BEAM_ZONE) * -(-cols // solver.BEAM_ZONE) if spread else None
        found.append((real, vram.beam_bytes(rows * cols, rows, cols, used, zones), used))
print(json.dumps({'same': same, 'found': found}))
'''
        env = {**os.environ, 'NUMBA_ENABLE_CUDASIM': '1', 'PYTHONIOENCODING': 'utf-8'}
        done = subprocess.run([sys.executable, '-c', script], cwd=ROOT, env=env, capture_output=True, text=True,
                              encoding='utf-8', timeout=300)
        self.assertEqual(done.returncode, 0, done.stderr)
        result = json.loads(done.stdout.strip().splitlines()[-1])
        if result is None:
            self.skipTest('gpubeam не импортируется: нет numba-cuda')
        self.assertTrue(all(result['same']))
        self.assertEqual(len(result['found']), 3)
        for real, estimate, width in result['found']:
            self.assertGreaterEqual(width, 4096)
            self.assertEqual(estimate, real)

    def test_board_beams_follow_solver_plan(self):
        """Набор поисков на видеокарте берётся из настоящего плана -f: он зависит от размера поля, долгого предела
        и числа процессов. На patch100_02 оценка - около 13,9 ГиБ, как у процесса решателя на RTX 5070 Ti."""
        from tools.exam import vram
        beams = vram.board_gpu_beams(INPUTS / 'patch100_02.txt')
        self.assertEqual({k: len(v) for k, v in beams.items()}, dict.fromkeys(vram.PLAN_KEYS, 1))
        self.assertTrue(13.5 * vram.GIB < beams['parallel_long'][0] < 14.2 * vram.GIB)
        # Пара GPU_MID на 20 x 20 - только в долгом параллельном плане
        beams = vram.board_gpu_beams(ROOT / 'benchmarks/cases/20x20_seed17_1-1-1-1.txt')
        self.assertEqual({k: len(v) for k, v in beams.items()},
                         {'parallel_long': 2, 'parallel_short': 0, 'single_long': 0, 'single_short': 0})
        self.assertEqual(vram.board_gpu_beams(INPUTS / 'square10.txt'), {k: [] for k in vram.PLAN_KEYS})
        # Подмена глобальных имён решателя снимается после оценки
        import solver
        self.assertFalse(solver._force)
        self.assertEqual(solver._run_candidate_plan.__name__, '_run_candidate_plan')

    def test_need_by_backend_and_limit(self):
        """Поиски идут по очереди, память освобождается после каждой задачи: и CUDA, и OpenCL берут самый большой;
        процессор видеопамяти не требует. Долгий план - от лимита больше ROUNDS_FORCE_MIN_SECONDS."""
        from tools.exam import vram
        import solver
        board = {'gpu_beams': {'parallel_long': [3, 5], 'parallel_short': [5], 'single_long': [], 'single_short': []}}
        long, short = solver.ROUNDS_FORCE_MIN_SECONDS + 1, solver.ROUNDS_FORCE_MIN_SECONDS
        settings = {'backend': 'cuda', 'workers': 8}
        self.assertEqual(vram.need_bytes(board, settings, long), 5)
        self.assertEqual(vram.need_bytes(board, dict(settings, backend='opencl'), long), 5)
        self.assertEqual(vram.need_bytes(board, settings, short), 5)
        self.assertIsNone(vram.need_bytes(board, dict(settings, backend='cpu'), long))
        self.assertIsNone(vram.need_bytes(board, dict(settings, workers=1), long))
        self.assertIsNone(vram.need_bytes({}, settings, long))

    def test_small_gpu_does_not_get_the_field(self):
        """Поле, которому не хватит видеопамяти одного ПК, получает другой; если не хватает всем, поле всё равно
        выдаётся, а вывод предупреждает. Процессор видеопамяти не требует."""
        from tools.exam import vram
        board = dict(describe(INPUTS / 'patch100_02.txt'), gpu_beams=vram.board_gpu_beams(INPUTS / 'patch100_02.txt'))

        def card(name, gib, backend='cuda'):
            p = profile(name, backend)
            p['hardware'] = {'gpu_memory_bytes': gib * vram.GIB if backend != 'cpu' else None}
            return MachineModel(p)

        def hosts(models):
            rows, _ = make_schedule({'p': board}, models, {}, {'p': {}}, {}, 1600, False, direct=True)
            return {r['host'] for r in rows}

        small, big = card('MX', 4), card('RTX', 16)
        self.assertEqual(hosts({'MX': small, 'RTX': big}), {'RTX'})
        # Выбор - по памяти, а не по имени ПК при равных профилях
        self.assertEqual(hosts({'MX': card('MX', 16), 'RTX': card('RTX', 4)}), {'MX'})
        self.assertEqual(hosts({'MX': small, 'CPU': card('CPU', 0, 'cpu')}), {'CPU'})
        notes = vram.shortage_notes({'p': board}, {'MX': small, 'RTX': big})
        self.assertEqual(len(notes), 1)
        self.assertIn('ПК MX не получает', notes[0])
        # Ни одному ПК не хватает: без ответа поле не остаётся
        self.assertEqual(hosts({'MX': small}), {'MX'})
        self.assertIn('ни на одном ПК', vram.shortage_notes({'p': board}, {'MX': small})[0])
        # Без объёма видеопамяти в профиле ограничения нет
        unknown = card('X', 0)
        unknown.profile['hardware'] = {}
        self.assertEqual(hosts({'X': unknown}), {'X'})
        self.assertEqual(vram.shortage_notes({'p': board}, {'X': unknown}), [])


class ExamFilesTests(unittest.TestCase):
    """Проверки двух команд на реальных файлах и жёсткой отсечки процесса."""

    def setUp(self):
        """Готовит изолированное поле с известным отрицательным оптимумом и рабочий каталог."""
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / 'packet' / 'a.txt'
        self.source.parent.mkdir()
        self.field = np.array([[1, 2], [-1, 3]])
        self.costs = [1000] * 4
        writeout_result(self.source, 0, self.field, self.costs, [])
        self.board = describe(self.source)
        self.state = self.root / 'state'
        self.state.mkdir()
        self.host = 'ПК'

    def test_plan_script_clock_and_module(self):
        """Строка из плана по часам решает поле с пробелами и кавычками. Секундный режим читает тот же ответ."""
        self.source = self.source.rename(self.source.with_name("поле $балл & O'Брайен ’.txt"))
        prof = self.root / 'profile.json'
        write_json(prof, profile())
        args = ['plan', str(self.source.parent), '--profiles', str(prof), '--state', str(self.state)]
        env = {**os.environ, 'PYTHONIOENCODING': 'utf-8', 'EXAM_TEST_PYTHON': sys.executable}
        options = dict(env=env, capture_output=True, encoding='utf-8', timeout=30)
        script = [sys.executable, str(ROOT / 'exam.py'), *args]
        end = (datetime.now() + timedelta(minutes=15)).strftime('%H:%M')
        run = subprocess.run([*script, '--endclock', end], cwd=self.root, check=True, **options)
        queue = self.state / 'queue.json'
        report = json.loads(queue.read_text(encoding='utf-8'))
        self.assertTrue(0 < report['remaining_s'] <= 900)
        row, = report['rows']
        command, = (line.removeprefix('\x1b[36mpython ').removesuffix('\x1b[39m') for line in run.stdout.splitlines() if line.startswith('\x1b[36mpython main.py '))
        # В окружении тестов интерпретатор может быть установлен только под именем python3.
        if os.name == 'nt':
            shell = ['powershell.exe', '-NoProfile', '-NonInteractive', '-Command',
                     '& $env:EXAM_TEST_PYTHON ' + command + '\nexit $LASTEXITCODE']
        else:
            shell = ['sh', '-c', 'exec "$EXAM_TEST_PYTHON" ' + command]
        subprocess.run(shell, cwd=ROOT, check=True, **options)
        self.assertEqual(validate_answer(self.source, Path(row['argv'][3]), True)['F'], -700)
        subprocess.run([*script, '--endclock', end], cwd=self.root, check=True, **options)
        for conflict in ([], ['--endclock', end, '--remaining', '0'], ['--endclock', '24:00']):
            with self.subTest(conflict=conflict):
                error = subprocess.run([*script, *conflict], cwd=self.root, **options)
                self.assertEqual(error.returncode, 2)
                self.assertIn('--endclock', error.stderr)
        subprocess.run([sys.executable, '-m', 'tools.exam', *args, '--remaining', '0'],
                       cwd=ROOT, check=True, **options)
        report = json.loads(queue.read_text(encoding='utf-8'))
        self.assertEqual((report['remaining_s'], report['rows'], report['score']), (0, [], -700))

    def test_accept_only_strict_fully_checked_improvement(self):
        """Ошибочный заголовок, запоздавший или худший ORDER не заменяют уже принятый."""
        first = attempt_path(self.state, self.board, self.host, 15)
        first.parent.mkdir(parents=True)
        writeout_result(first, -2700, self.field, self.costs, [[3, 1], [3, 2], [3, 1]])
        params = self.source, self.board, [self.host], self.state, [], []
        self.assertEqual(collect(*params)[0]['F'], -2700)
        other = first.with_name('240_SOLVED.txt')
        writeout_result(other, -699, self.field, self.costs, [[3, 1]])
        found, _, warnings = collect(*params)
        self.assertEqual(found['F'], -2700)
        self.assertTrue(warnings)
        writeout_result(other, -700, self.field, self.costs, [[3, 1]])
        self.assertEqual(collect(*params, deadline=0)[0]['F'], -2700)
        found, attempts, warnings = collect(*params)
        self.assertEqual((found['F'], found['optimal'], attempts[self.host, 15], warnings), (-700, True, -2700, []))
        saved = self.state / 'best' / 'a.txt_SOLVED.txt'
        content = saved.read_bytes()
        other.write_bytes(first.read_bytes())
        self.assertEqual(collect(*params)[0]['F'], -700)
        self.assertEqual(content, saved.read_bytes())

    def test_plan_entry_inputs_failed_and_recalculation(self):
        """Обычная команда разделяет ошибочные, нерешаемые, завершённые и ещё доступные поля."""
        p = self.root / 'p.json'
        write_json(p, profile())
        bad = self.source.with_name('bad.txt')
        bad.write_text('сломано', encoding='utf-8')
        impossible = self.source.with_name('odd.txt')
        writeout_result(impossible, 0, np.array([[2, 1], [3, -1]]), self.costs, [])
        args = Namespace(inputs=self.source.parent, state=self.state, profiles=[p], remaining=3600, answers=[],
                         busy=[], failed=[], allow_skip=False, output=self.root / 'plan.json')
        with redirect_stdout(io.StringIO()):
            report = plan_exam(args)
            self.assertEqual(set(report['errors']), {'bad.txt', 'odd.txt'})
            row, = report['rows']
            self.assertIn('--cpu', row['argv'])
            self.assertIn('-f', row['argv'])
            args.failed = [(self.host, self.source.name, row['limit'])]
            self.assertNotIn(row['limit'], [r['limit'] for r in plan_exam(args)['rows']])
            args.failed = []
            writeout_result(self.source.with_name('a.txt_SOLVED.txt'), -700, self.field, self.costs, [[3, 1]])
            report = plan_exam(args)
            self.assertEqual((report['rows'], report['score']), ([], -700))
            args.allow_skip = True
            self.assertEqual(plan_exam(args)['score'], 0)
        self.assertEqual(json.loads(args.output.read_text(encoding='utf-8'))['best']['a.txt']['cost'], 1000)

    def test_longer_limit_shrinks_by_planning_time(self):
        """Лимит за измеренными, подобранный под всё окно ПК, сокращается на время подбора очереди, а измеренная
        строка, вышедшая за срок, отбрасывается."""
        p = self.root / 'p.json'
        write_json(p, profile())
        args = Namespace(inputs=self.source.parent, state=self.state, profiles=[p], remaining=3600, answers=[],
                         busy=[], failed=[], allow_skip=False, output=self.root / 'plan.json')
        row = dict(host=self.host, field=self.source.name, kind='first', limit=3500, wall_s=3610, start_s=0,
                   finish_s=3610, expected_f=-700, gain=-700, anchors='dense48')
        for beyond in (True, False):
            with self.subTest(beyond=beyond), redirect_stdout(io.StringIO()), \
                    mock.patch('tools.exam.planning.make_schedule', return_value=([dict(row, beyond=beyond)], False)):
                report = plan_exam(args)
            if beyond:
                kept, = report['rows']
                self.assertEqual(kept['wall_s'], report['remaining_s'])
                self.assertEqual(kept['limit'], 3500 - (3610 - report['remaining_s']))
            else:
                self.assertEqual(report['rows'], [])

    def test_equal_free_paths_and_cost_beyond_int64(self):
        """Равная F сохраняет первый ORDER, а сумма очень дорогих ходов остаётся целым Python."""
        prices = (0, 2 ** 62) if np.iinfo(int).max >= 2 ** 62 else (0,)
        for price in prices:
            costs = [price] * 4
            writeout_result(self.source, 0, self.field, costs, [])
            board = describe(self.source)
            first = attempt_path(self.state, board, self.host, 15)
            first.parent.mkdir(parents=True)
            writeout_result(first, 300 - 3 * price, self.field, costs, [[3, 1], [3, 2], [3, 1]])
            params = self.source, board, [self.host], self.state, [], []
            self.assertEqual(collect(*params)[0]['cost'], 3 * price)
            better = first.with_name('20_SOLVED.txt')
            writeout_result(better, 300 - price, self.field, costs, [[3, 1]])
            found = collect(*params)[0]
            self.assertEqual(found['F'], 300 - price)
            self.assertEqual(found['moves'], 3 if price == 0 else 1)

    def test_profile_rejects_duplicate_host_solver_mismatch_and_leak(self):
        """Изменённая версия, посторонняя расстановка и второй профиль одного ПК отклоняются."""
        data = profile()
        p, q = self.root / 'a.json', self.root / 'b.json'
        write_json(p, data)
        write_json(q, {**data, 'name': 'другое имя'})
        with self.assertRaises(ValueError):
            load_models([p, q])
        for changes in ({'solver': 'другая сборка'}, {'complete': False},
                        {'cases': {**data['cases'], 'heldout': describe(INPUTS / 'dense64.txt')}}):
            write_json(q, {**data, **changes})
            with self.assertRaises(ValueError):
                load_models([q])
        write_json(q, {**data, 'name': 'ПК2', 'host': 'ПК2', 'commit': 'только документация',
                       'solver_commit': data['commit']})
        self.assertEqual(set(load_models([p, q])), {self.host, 'ПК2'})

    def test_native_cpu_command_and_imported_attempt(self):
        """Запускает команду из плана, проверяет ответ и повторно открывает сессию без внешнего каталога."""
        remote = self.root / 'returned'
        out = attempt_path(remote, self.board, self.host, 15)
        out.parent.mkdir(parents=True)
        settings = dict(backend='cpu', device=None, workers=1)
        args = solver_args(settings, self.source, out, 15)
        subprocess.run([sys.executable, *args], cwd=ROOT, check=True, capture_output=True, timeout=30)
        self.assertEqual(validate_answer(self.source, out, True)['F'], -700)
        params = self.source, self.board, [self.host], self.state
        self.assertEqual(collect(*params, [remote], [])[1][self.host, 15], -700)
        self.assertEqual(collect(*params, [], [])[1][self.host, 15], -700)
        opencl = solver_args(dict(settings, backend='opencl', device='1:3'), self.source, out, 20)
        self.assertEqual(opencl[-2:], ['--opencl', '1:3'])

    def test_cpu_calibration_keeps_every_timeout_without_a_score(self):
        """На медленном ПК все этапы записываются даже при отсутствии единственного полного ответа."""
        def cutoff(source, folder, stem, settings, limit, deadline):
            """Возвращает модель отсечки и проверяет режим вызова без запуска поиска."""
            self.assertTrue(source.is_file() and folder.is_dir())
            self.assertEqual(settings['backend'], 'cpu')
            self.assertGreater(deadline, time.monotonic())
            return dict(limit=limit, status='timeout', wall_s=2.0, gpu_used=False)

        output = self.root / 'profiles' / 'test.json'
        args = Namespace(workers=1, name=self.host, output=output, cpu=True, cuda=False, opencl=None)
        with (mock.patch('tools.exam.calibration.measure', side_effect=cutoff),
              mock.patch('tools.exam.calibration.tempfile.gettempdir', return_value=str(self.root)),
              redirect_stdout(io.StringIO())):
            calibrate(args)
            with self.assertRaises(ValueError):
                calibrate(args)
            with mock.patch('solver.gpubeam', None), self.assertRaisesRegex(ValueError, 'CUDA'):
                calibrate(Namespace(**{**vars(args), 'cpu': False, 'cuda': True, 'output': self.root / 'gpu.json'}))
        m = load_models([output])[self.host]
        self.assertEqual(len(m.profile['runs']), sum(len(tasks) for _, _, tasks in STAGES))     # 16 замеров
        self.assertEqual(m.predict(self.board), [])
        self.assertFalse(any('F' in row for row in m.profile['runs']))
        rows, _ = make_schedule({'a': self.board}, {self.host: m}, {}, {'a': {}}, {}, 100, False)
        self.assertEqual((rows[0]['kind'], rows[0]['gain'], rows[0]['wall_s']), ('first_window', None, 100))
        self.assertEqual(make_schedule({'a': self.board}, {self.host: m}, {}, {'a': {}}, {}, 3, False)[0], [])

    def test_watchdog_and_stage_budgets(self):
        """Ждущий процесс прерывается по часам, сумма окон оставляет две минуты резерва до двух часов."""
        self.assertEqual(CALIBRATION_SECONDS, sum(seconds for _, seconds, _ in STAGES))
        self.assertEqual(2 * 3600 - CALIBRATION_SECONDS, 120)
        self.assertEqual({key for stage, _, tasks in STAGES if stage == 'long' for key, _ in tasks},
                         {'dense48', 'dense100', 'cross72', 'walk84', 'patch32'})
        self.assertEqual(len(SHORT), 8)
        start = time.monotonic()
        code, _, cut = watched([sys.executable, '-c', 'import time; time.sleep(30)'],
                               start + 0.3, self.root / 'timeout.log')
        self.assertTrue(cut)
        self.assertIsNone(code)
        self.assertLess(time.monotonic() - start, 10)

    def test_area_control_partitions_whole_packet(self):
        """Два ПК получают непересекающиеся очереди solve_all на один и тот же час."""
        profiles = [self.root / 'cpu.json', self.root / 'rtx.json']
        write_json(profiles[0], profile('CPU'))
        write_json(profiles[1], profile('RTX', 'cuda'))
        folder = self.root / 'control'
        subprocess.run([sys.executable, 'docs/exam/compare.py', '--prepare-control', '--profiles',
                        *profiles, '--output', folder], cwd=ROOT, check=True, capture_output=True, timeout=30)
        report = json.loads((folder / 'control.json').read_text(encoding='utf-8'))
        self.assertEqual(report['CPU']['fields'], ['patch100_02.txt'])
        self.assertEqual(report['RTX']['fields'], ['dense64.txt', 'split22.txt'])
        for host, row in report.items():
            self.assertTrue((ROOT / row['argv'][1]).is_file(), row['argv'][1])
            self.assertEqual(row['argv'][3:6], ['-T', '3600', '-f'])
            self.assertEqual({p.name for p in Path(row['argv'][2]).glob('*.txt')}, set(row['fields']))
            self.assertEqual('--cpu' in row['argv'], host == 'CPU')
