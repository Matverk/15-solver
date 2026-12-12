"""Распределение запусков main.py с общим дедлайном и независимыми очередями ПК."""
from dataclasses import dataclass
from fractions import Fraction
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import median_low
import time

from defines import TILE_REWARD, TIME_LIM_ARG
from tools.solve_all import tests_in
from solver import MAX_WORKERS
from .common import CASES, SHORT, VERSION, describe, exclusive, solver_args, solver_digest, write_json
from . import vram
from .model import MachineModel, Prediction
from .results import attempt_path, collect


PLAN_COLUMNS = (
    ('ПК', 9), ('Поле', 20), ('Порядок', 7), (TIME_LIM_ARG[0], 4),
    ('До ответа, с', 12), ('Конец от сейчас, с', 18), ('Прибавка F', 10), ('Попытка', 7),
)


def load_models(paths):
    """Читает завершённые профили разных ПК и сверяет код, поля и результаты калибровки."""
    expected = {k: describe(p) for k, p in CASES.items()}
    digest = solver_digest()
    machines, hosts, identities, commits = {}, {}, set(), set()
    for path in paths:
        try:
            p = json.loads(path.read_text(encoding='utf-8-sig'))
            if p['version'] != VERSION or p['solver'] != digest or p['complete'] is not True:
                raise ValueError('Нужен завершённый профиль текущей версии решателя')
            name, host = p['name'], p['host'].casefold()
            identity = p.get('machine_id')
            duplicate_host = host in hosts and (not identity or hosts[host] is None)
            if (not isinstance(name, str) or not name.strip() or not host or name in machines
                    or duplicate_host or (identity and identity in identities)):
                raise ValueError('У каждого физического ПК должен быть один профиль и уникальное имя')
            settings = p['settings']
            if (type(settings['workers']) is not int or not 1 <= settings['workers'] <= MAX_WORKERS
                    or settings['backend'] not in ('cpu', 'cuda', 'opencl')
                    or (settings['backend'] == 'opencl' and not settings['device'])):
                raise ValueError('Некорректные параметры запуска ПК')
            if {k: b['id'] for k, b in p['cases'].items()} != {k: b['id'] for k, b in expected.items()}:
                raise ValueError('Набор калибровочных полей или цен отличается')
            p['cases'] = expected
            seen = set()
            for row in p['runs']:
                key, stage, limit = row['case'], row['stage'], row['limit']
                if stage == 'warmup':
                    continue
                triple = (stage, key, limit)
                if (triple in seen or row['status'] not in ('timeout', 'ok', 'error', 'invalid')
                        or not isfinite(row['wall_s']) or row['wall_s'] < 0):
                    raise ValueError('Некорректная строка измерения')
                seen.add(triple)
                b = expected[key]
                if row['status'] == 'ok' and (row['full'] is not True
                        or any(type(row[k]) is not int for k in ('F', 'cost', 'placed'))
                        or row['placed'] != b['rows'] * b['cols'] - 1
                        or not isfinite(row['verified_s']) or row['verified_s'] <= 0
                        or row['cost'] < b['lower_cost'] or row['F'] != TILE_REWARD * row['placed'] - row['cost']):
                    raise ValueError('Некорректное измерение полного ответа')
            required = {('short', k, t) for k, t in SHORT.items()}
            required.update([('medium', 'dense48', 240), ('long', 'dense48', 1140), ('long', 'dense100', 1140),
                             ('long', 'cross72', 1140), ('long', 'walk84', 1140), ('long', 'patch32', 1140)])
            if seen != required:
                raise ValueError('Пропущены или добавлены измерения')
            hosts[host] = identity
            if identity:
                identities.add(identity)
            revision = p.get('solver_commit') or p['commit']
            if revision:
                commits.add(revision)
            machines[name] = MachineModel(p)
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            raise ValueError(f'Некорректный профиль {path}: {exc}') from exc
    if len(commits) > 1:
        raise ValueError('Профили сняты на разных коммитах')
    return machines


@dataclass(frozen=True)
class Choice:
    """Один новый запуск, стоимость которого полностью занимает один ПК."""

    host: str
    field: str
    prediction: Prediction
    gain: int
    first: bool
    gpu: bool


def choices_for(name, board, machines, best, history, allow_skip, direct=False, room=None):
    """Формирует одиночные попытки для поля с учётом подтверждённой F и прежних лимитов. При direct первый
    ответ не ограничен самым быстрым вариантом: подбор сразу берёт выгодный лимит, сохраняя покрытие полей.
    room - свободное время ПК, с: лимиты длиннее измеренных подбираются под всё время и под его половину."""
    if (best and best['optimal']) or (allow_skip and board['upper_f'] <= 0):
        return []
    choices = []
    windows = {host: (room[host], room[host] // 2) if room else () for host in machines}
    estimates_by_host = {host: model.predict(board, windows=windows[host]) for host, model in machines.items()}
    short = {h: p for h, estimates in estimates_by_host.items() for p in estimates if p.short}
    offsets = [history[h, p.limit] - p.score for h, p in short.items() if history.get((h, p.limit)) is not None]
    prepared = {}
    for host, estimates in estimates_by_host.items():
        model = machines[host]
        if offsets and host in short:
            original = short[host]
            measured = history.get((host, original.limit))
            # Поправка от реального короткого ORDER сохраняет разницу между профилями двух ПК.
            base = measured if measured is not None else min(board['upper_f'], original.score + median_low(offsets))
            estimates = model.predict(board, known_short=base, windows=windows[host])
        # Продолжение кривой короче уже сделанной попытки этого ПК не обещает прибавки к её фактической F
        tried = max([0, *(t for h, t in history if h == host)])
        prepared[host] = [p for p in estimates if (host, p.limit) not in history and not (p.beyond and p.limit <= tried)]
    # Без видеопамяти на поиск поля решатель пропустит вариант на видеокарте, и прогноз профиля не сбудется
    # (vram.fits). Такие запуски остаются, только если поле не помещается ни на один ПК: иначе оно осталось бы
    # без ответа. Отбор - до выбора страховочной попытки, чтобы ею стал самый быстрый подходящий запуск
    suitable = {host: [p for p in estimates if vram.fits(machines[host].profile, board, p.limit)]
                for host, estimates in prepared.items()}
    if any(suitable.values()):
        prepared = suitable
    for host, estimates in prepared.items():
        model = machines[host]
        if best is None and not allow_skip and not direct and estimates:
            # Сначала получаем страховочный ORDER. Отсечённый короткий замер может оставить лишь длинный.
            # С --direct страховки нет: длинная попытка без ответа оставит поле пустым до пересчёта.
            estimates = [min(estimates, key=lambda p: (p.seconds, -p.score))]
        incumbent = 0 if best is None else best['F']
        for p in estimates:
            gain = (max(0, p.score) - max(0, incumbent)) if allow_skip else p.score - incumbent
            if (best is not None or allow_skip) and gain <= 0:
                continue
            choices.append(Choice(host, name, p, gain, best is None, model.profile['settings']['backend'] != 'cpu'))
    return choices


def allocate(groups, busy, remaining, allow_skip, width=512):
    """Подбирает сочетание попыток по бюджетам ПК. Возвращает очередь и факт ограничения перебора."""
    hosts = list(busy)
    indexes = {h: i for i, h in enumerate(hosts)}
    empty = tuple(busy.values())
    # Для одинаковой загрузки остаётся только лучший набор. На больших пакетах ограничиваем число состояний.
    states = {empty: (0, 0, 0, ())}
    truncated = False
    greedy = empty
    for options in groups:
        expanded = states.copy()
        for loads, (coverage, score, gpu_time, selected) in states.items():
            for opt in options:
                i = indexes[opt.host]
                elapsed = loads[i] + opt.prediction.seconds
                if elapsed > remaining:
                    continue
                new_load = loads[:i] + (elapsed,) + loads[i+1:]
                value = (coverage + int(opt.first and not allow_skip), score + opt.gain,
                         gpu_time - (opt.prediction.seconds if opt.gpu else 0))
                prior = expanded.get(new_load)
                if prior is None or value > prior[:3]:
                    expanded[new_load] = (*value, selected + (opt,))
        feasible = [o for o in options if greedy[indexes[o.host]] + o.prediction.seconds <= remaining
                    and ((o.first and not allow_skip) or o.gain > 0)]
        if feasible:
            # Сохраняем также путь с ранним освобождением ПК, даже если текущая сумма F у него ниже.
            next_job = min(feasible, key=lambda o: (greedy[indexes[o.host]] + o.prediction.seconds, -o.gain))
            i = indexes[next_job.host]
            greedy = greedy[:i] + (greedy[i] + next_job.prediction.seconds,) + greedy[i+1:]
        if len(expanded) > width:
            truncated = True
            # Часть мест оставляем лёгким наборам: они могут вместить больше следующих заданий.
            best = sorted(expanded, key=lambda k: (expanded[k][:2], -max(k), -sum(k), expanded[k][2]), reverse=True)
            light = sorted(expanded, key=lambda k: (sum(k), max(k), -expanded[k][0], -expanded[k][1]))
            kept = dict.fromkeys([greedy, *best[:3 * width // 4], *light[:width // 4]])
            expanded = {key: expanded[key] for key in list(kept)[:width]}
        states = expanded
    load = max(states, key=lambda k: (states[k][:2], -max(k), -sum(k), states[k][2]))
    return states[load][3], truncated


def measured_rows(groups, offsets, remaining, allow_skip, scarcity, longer=None):
    """Возвращает строки измеренных вариантов и продвигает время освобождения назначенных ПК. longer(opt, окно) -
    самый выгодный вариант того же запуска, помещающийся в окно, или None: так расходуется остаток времени ПК."""
    chosen, limited = allocate(groups, offsets, remaining, allow_skip)
    for host in offsets if longer else ():
        # Подбор знает лишь окна «весь остаток» и «половина» (choices_for), а на больших пакетах отбрасывает часть
        # сочетаний, поэтому у ПК остаётся время. Его по очереди получает запуск с наибольшей прибавкой
        while True:
            own = [o for o in chosen if o.host == host]
            left = remaining - offsets[host] - sum(o.prediction.seconds for o in own)
            best = None
            for opt in own if left > 0 else ():
                new = longer(opt, opt.prediction.seconds + left)
                if new and new.gain > opt.gain and (best is None or new.gain - opt.gain > best[1].gain - best[0].gain):
                    best = opt, new
            if best is None:
                break
            chosen = tuple(best[1] if o is best[0] else o for o in chosen)
    ordered = sorted(chosen, key=lambda o: (not o.first, scarcity[o.field] if o.first else -Fraction(o.gain, o.prediction.seconds),
                                            o.prediction.seconds, o.field))
    rows = []
    for opt in ordered:
        p = opt.prediction
        start = offsets[opt.host]
        offsets[opt.host] += p.seconds
        rows.append({'host': opt.host, 'field': opt.field, 'kind': 'first' if opt.first else 'repeat',
                     'limit': p.limit, 'wall_s': p.seconds, 'start_s': start, 'finish_s': offsets[opt.host],
                     'expected_f': p.score, 'gain': opt.gain, 'anchors': p.anchors, 'beyond': p.beyond})
    return rows, limited


def make_schedule(boards, machines, results, history, active, remaining, allow_skip, direct=False):
    """Строит очереди, учитывая незавершённые запуски и уже проверенные ответы. direct - первый ответ сразу
    с выгодным лимитом, без короткой страховочной попытки (choices_for)."""
    offsets = {h: min(remaining, active.get(h, ('', 0))[1]) for h in machines}
    busy_fields = {name for name, _ in active.values()}
    groups, scarcity, unknown = [], {}, {}
    room = {h: remaining - offsets[h] for h in machines}
    for name, board in boards.items():
        if name in busy_fields:
            continue
        options = [opt for opt in choices_for(name, board, machines, results.get(name), history[name], allow_skip,
                                              direct, room)
                   if offsets[opt.host] + opt.prediction.seconds <= remaining]
        if options:
            scarcity[name] = len({opt.host for opt in options})
            groups.append(options)
        elif not allow_skip and name not in results:
            trials = []
            for host, model in machines.items():
                trial = model.censored_short(board)
                if trial and (host, trial[0]) not in history[name] and offsets[host] + trial[1] < remaining:
                    trials.append((host, *trial))
            # Видеопамять - как в choices_for: ПК без неё получает попытку, только если подходящего нет
            fitting = [t for t in trials if vram.fits(machines[t[0]].profile, board, t[1])]
            trials = fitting or trials
            if trials:
                unknown[name] = trials
    groups.sort(key=lambda g: (not g[0].first, scarcity[g[0].field], min(o.prediction.seconds for o in g), g[0].field))
    # Опыт с отсечкой даёт шанс на первый обязательный ORDER до расходования времени на повторы.
    deferred = [g for g in groups if not g[0].first] if unknown else []
    if deferred:
        groups = [g for g in groups if g[0].first]
    def longer(opt, window):
        """Самый выгодный вариант запуска opt на том же ПК, помещающийся в window секунд, или None."""
        room = {h: window if h == opt.host else 0 for h in machines}
        found = [o for o in choices_for(opt.field, boards[opt.field], machines, results.get(opt.field),
                                        history[opt.field], allow_skip, direct, room)
                 if o.host == opt.host and o.first == opt.first and o.prediction.seconds <= window]
        return max(found, key=lambda o: (o.gain, -o.prediction.seconds), default=None)

    # Остаток времени ПК отдаётся длинным запускам последним подбором: первые ответы после отсечки идут раньше
    rows, limited = measured_rows(groups, offsets, remaining, allow_skip, scarcity, None if unknown else longer)
    taken = busy_fields | {r['field'] for r in rows}
    pending = sorted(unknown, key=lambda n: (len(unknown[n]), n))
    for index, name in enumerate(pending):
        feasible = [(h, t, floor) for h, t, floor in unknown[name] if offsets[h] + floor < remaining]
        if not feasible:
            continue
        host, limit, floor = min(feasible, key=lambda x: (offsets[x[0]] + x[2], x[0]))
        others = sum(any(h == host for h, _, _ in unknown[n]) for n in pending[index:])
        window = max(floor + 1, (remaining - offsets[host]) // others)
        rows.append({'host': host, 'field': name, 'kind': 'first_window', 'limit': limit, 'wall_s': window,
                     'start_s': offsets[host], 'finish_s': offsets[host] + window,
                     'expected_f': None, 'gain': None, 'anchors': None})
        offsets[host] += window
        taken.add(name)
    if deferred:
        repeats, cut = measured_rows(deferred, offsets, remaining, allow_skip, scarcity, longer)
        rows.extend(repeats)
        limited |= cut
        taken.update(r['field'] for r in repeats)
    # Свободный хвост можно отдать неизвестному лимиту лишь после получения обязательных ответов.
    if allow_skip or all(name in results for name in boards):
        for host in sorted(machines, key=lambda h: offsets[h]):
            left = remaining - offsets[host]
            model = machines[host]
            # Хвост может встретить тот же перерасход, что и самый дорогой измеренный запуск.
            extra = ceil(max([10, *(r['wall_s'] - r['limit'] for r in model.runs.values()
                                    if r['status'] in ('ok', 'timeout'))]))
            limit = left - extra
            eligible = []
            for name, board in boards.items():
                result = results.get(name)
                if name in taken or (result and result['optimal']) or (allow_skip and board['upper_f'] <= 0):
                    continue
                prior = [t for (h, t) in history[name] if h == host]
                predicted = model.predict(board)
                # Дополнительный запуск необязателен: ПК без видеопамяти на поиск поля его не получает
                if (limit > max([0, *prior, *(p.limit for p in predicted)]) and predicted
                        and vram.fits(model.profile, board, limit)):
                    score = result['F'] if result else 0
                    eligible.append((board['upper_f'] - (max(0, score) if allow_skip else score), name))
            if eligible:
                _, name = max(eligible)
                rows.append({'host': host, 'field': name, 'kind': 'explore', 'limit': limit, 'wall_s': left,
                             'start_s': offsets[host], 'finish_s': remaining, 'expected_f': None,
                             'gain': None, 'anchors': None})
                taken.add(name)
    return sorted(rows, key=lambda r: (r['host'], r['start_s'])), limited


def print_plan_table(busy, rows, boards):
    """Печатает общую таблицу текущих попыток из busy и запланированных запусков из rows. Размеры полей
    (строки x столбцы) берутся из boards."""
    sized = {name: f'{name} ({b["rows"]}x{b["cols"]})' for name, b in boards.items()}
    table = [tuple(title for title, _ in PLAN_COLUMNS)]
    for host, (name, seconds) in busy.items():
        table.append((host, sized[name], 1, '—', seconds, seconds, '—', 'уже выполняется'))
    labels = {'first': 'первый ответ', 'repeat': 'улучшение', 'explore': 'неизмеренный лимит',
              'first_window': 'первый ответ после отсечки'}
    for r in rows:
        gain = 'неизвестна' if r['gain'] is None else r['gain']
        duration = f"окно {r['wall_s']}" if r['expected_f'] is None else r['wall_s']
        table.append((r['host'], sized[r['field']], r['position'], r['limit'], duration,
                      r['finish_s'], gain, labels[r['kind']]))

    # Длинное имя или оценка F расширяет столбец сразу во всех строках, включая заголовок.
    widths = [width for _, width in PLAN_COLUMNS]
    for row in table:
        for i, value in enumerate(row):
            widths[i] = max(widths[i], len(str(value)))
    for row in table:
        print(' | '.join(str(value).ljust(width) for value, width in zip(row, widths)))


def plan_exam(args, start=None):
    """Выдаёт очереди по параметрам plan, отсчитывая остаток от момента вызова команды."""
    start = time.monotonic() if start is None else start
    if not 0 <= args.remaining <= 3600:
        raise ValueError('Остаток часа должен быть от 0 до 3600 секунд')
    inputs = args.inputs.resolve()
    sources = {Path(p).name: Path(p) for p in tests_in(inputs)}
    if not sources:
        raise ValueError('В каталоге заданий нет входных файлов *.txt')
    machines = load_models(args.profiles)
    boards, errors, memory_notes = {}, {}, []
    for name, source in sources.items():
        try:
            b = describe(source)
            if b['solvable']:
                boards[name] = b
            else:
                errors[name] = 'Из этого расположения нельзя собрать поле полностью'
        except (ValueError, IndexError, OverflowError, OSError) as exc:
            errors[name] = str(exc)
            continue
        if name in boards:
            try:
                b['gpu_beams'] = vram.board_gpu_beams(source)
            except Exception as exc:    # без оценки поле выдаётся любому ПК, а сбой не должен сорвать план зачёта
                memory_notes.append(f'{name}: видеопамять не оценена ({type(exc).__name__}: {exc})')
    active, failures = {}, {n: [] for n in boards}
    for kind, entries in [('busy', args.busy), ('failed', args.failed)]:
        for host, name, value in entries:
            number = int(value)
            if host not in machines or name not in boards or number <= 0:
                raise ValueError(f'Некорректная {kind}-попытка: {host} {name} {number}')
            if kind == 'failed':
                failures[name].append((host, number))
            elif host in active or any(n == name for n, _ in active.values()):
                raise ValueError('Один ПК или одно поле указано дважды среди активных запусков')
            else:
                active[host] = (name, number)
    if any(not folder.is_dir() for folder in args.answers):
        raise ValueError('Каталог с готовыми ответами не найден')
    state = (args.state or inputs / '.exam').resolve()
    output = (args.output or state / 'queue.json').resolve()
    protected = {*sources.values(), *(p.resolve() for p in args.profiles), state / '.lock'}
    if output in protected or any(output.is_relative_to(state / d) for d in ('best', 'attempts', 'history')):
        raise ValueError('Для отчёта нужен путь отдельно от входов, профилей и сохранённых ответов')
    state.mkdir(parents=True, exist_ok=True)
    best, history, warnings = {}, {}, []
    with exclusive(state / '.lock'):
        for n, board in boards.items():
            found, history[n], problems = collect(sources[n], board, machines, state, args.answers,
                                                   failures[n], start + args.remaining)
            if found is not None:
                best[n] = found
            warnings.extend(problems)
        spent = ceil(time.monotonic() - start)
        remaining = max(0, args.remaining - spent)
        busy = {h: (n, max(0, s - spent)) for h, (n, s) in active.items()}
        # Namespace из docs/exam/compare.py и тестов может не содержать нового ключа
        direct = getattr(args, 'direct', False)
        rows, limited = make_schedule(boards, machines, best, history, busy, remaining, args.allow_skip, direct)
        # На больших пакетах подбор очередей сам расходует часть оставшихся секунд.
        spent = ceil(time.monotonic() - start)
        remaining = max(0, args.remaining - spent)
        busy = {h: (n, max(0, s - spent)) for h, (n, s) in active.items()}
        ends = {h: busy.get(h, ('', 0))[1] for h in machines}
        usable = []
        for row in rows:
            host = row['host']
            end = ends[host] + row['wall_s']
            if end > remaining and row['kind'] == 'explore':
                field = row['field']
                limit = row['limit'] - (end - remaining)
                previous = [t for h, t in history[field] if h == host]
                measured = [p.limit for p in machines[host].predict(boards[field])]
                if limit > max([0, *previous, *measured]):
                    row.update(limit=limit, wall_s=remaining - ends[host])
                    end = remaining
            elif end > remaining and row.get('beyond') and row['limit'] > end - remaining:
                # Лимит подобран под всё окно ПК, и подбор очереди мог съесть несколько его секунд
                row.update(limit=row['limit'] - (end - remaining), wall_s=remaining - ends[host])
                end = remaining
            elif end > remaining and row['kind'] == 'first_window':
                _, floor = machines[host].censored_short(boards[row['field']])
                if remaining - ends[host] > floor:
                    row['wall_s'] = remaining - ends[host]
                    end = remaining
            if end <= remaining:
                row.update(start_s=ends[host], finish_s=end)
                ends[host] = end
                usable.append(row)
        rows = usable
        sequence = {h: 0 for h in machines}
        for row in rows:
            host, name = row['host'], row['field']
            sequence[host] += 1
            row['position'] = sequence[host] + int(host in active)
            answer = attempt_path(state, boards[name], host, row['limit'])
            answer.parent.mkdir(parents=True, exist_ok=True)
            row['argv'] = ['python', *solver_args(machines[host].profile['settings'], sources[name], answer, row['limit'])]
        planned = {r['field'] for r in rows} | {n for n, _ in active.values()}
        missed = {}
        for n, b in boards.items():
            if n in best or n in planned:
                continue
            if args.allow_skip and b['upper_f'] <= 0:
                missed[n] = 'Пропуск даёт не меньше очков, чем верхняя граница'
            elif not any(model.predict(b) for model in machines.values()):
                missed[n] = 'На похожих полях ни один ПК не дал проверенного ответа в измеренных окнах'
            else:
                missed[n] = 'Нет выбранного запуска в оставшемся бюджете'
        memory_notes += vram.shortage_notes(boards, machines)
        report = {'version': VERSION, 'profiles': {h: str(p.resolve()) for h, p in zip(machines, args.profiles)},
                  'remaining_s': remaining, 'allow_skip': args.allow_skip, 'direct': direct, 'busy': busy,
                  'best': best, 'best_dir': str(state / 'best'),
                  'score': sum(max(0, r['F']) if args.allow_skip else r['F'] for r in best.values()),
                  'boards': boards, 'errors': errors, 'warnings': warnings, 'unassigned': missed, 'rows': rows,
                  'bounded_search': limited, 'vram_warnings': memory_notes}
        write_json(output, report)
    print(f'Проверено полных ответов {len(best)} из {len(boards)}, сумма F {report["score"]}. Остаток {remaining} с.')
    print_plan_table(busy, rows, boards)
    for name, message in errors.items():
        print(f'Ошибка поля {name}: {message}')
    for name, message in missed.items():
        print(f'{name}: {message}')
    for warning in warnings:
        print(f'Ответ не принят: {warning}')
    for note in memory_notes:
        print(f'Видеопамять: {note}')
    if limited:
        print('Число сочетаний превысило ширину перебора. Расписание приближённое.')
    print(f'Очереди и аргументы запуска записаны в {output}')
    return report
