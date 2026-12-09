"""Команды калибровки ПК и построения очереди зачёта."""
import argparse
from datetime import datetime, timedelta
import os
from pathlib import Path
from colorama import Fore
import platform
import re
import shlex
import time
import defines as ud


def seconds_until_endclock(value, now):
    """Переводит местное ЧЧ:ММ в целые секунды от момента now в пределах часа зачёта."""
    if not re.fullmatch(r'(?:[01][0-9]|2[0-3]):[0-5][0-9]', value):
        raise ValueError('Для --endclock укажите время от 00:00 до 23:59 в формате ЧЧ:ММ')
    hours, minutes = map(int, value.split(':'))
    end = now.replace(hour=hours, minute=minutes, second=0, microsecond=0)
    started = now.timestamp()
    # Без даты выбираем ближайшее совпадение часов, чтобы тот же срок работал по обе стороны полуночи.
    dates = (end + timedelta(days=shift) for shift in (0, -1, 1))
    seconds = min((date.timestamp() - started for date in dates), key=abs)
    return max(0, min(3600, int(seconds)))


def solver_command(argv):
    """Превращает аргументы попытки в команду для PowerShell или POSIX-оболочки из корня проекта."""
    from .common import ROOT
    args = argv.copy()
    for i in (2, 3):
        path = Path(args[i])
        args[i] = (path.relative_to(ROOT) if path.is_relative_to(ROOT) else path).as_posix()
    if os.name != 'nt':
        return shlex.join(args)
    # В одинарных строках PowerShell также распознаёт типографские апострофы.
    for i, arg in enumerate(args):
        if not re.fullmatch(r'[\w./:-]+', arg):
            args[i] = "'" + re.sub("['‘’‚‛]", r"'\g<0>", arg) + "'"
    return ' '.join(args)


def main():
    """Читает параметры двух команд и сообщает ошибки ввода оператору."""
    start = time.monotonic()
    started_at = datetime.now()
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    cal = sub.add_parser('calibrate', help='Снять часовой профиль этого ПК')
    cal.add_argument('--name', default=platform.node(), help='Уникальное имя ПК')
    cal.add_argument('--output', type=Path, default=Path('profile.json'), help='Новый файл профиля')
    cal.add_argument(ud.PROC_NUM_ARG[0], dest='workers', type=int, default=0, help='Работники, 0 — автоматический выбор')
    group = cal.add_mutually_exclusive_group()
    group.add_argument(*ud.CPU_SOLVE_ARG, dest='cpu', action='store_true', help='Только процессор')
    group.add_argument('--cuda', action='store_true', help='Требовать доступную физическую видеокарту CUDA')
    group.add_argument(*ud.OPENCL_ARG, dest='opencl', metavar='P:D', help='Платформа и устройство OpenCL')
    plan = sub.add_parser('plan', help='Распределить задачи на оставшееся время')
    plan.add_argument('inputs', type=Path, help='Каталог исходных полей')
    plan.add_argument('--profiles', nargs='+', required=True, type=Path, help='Профили разных ПК')
    budget = plan.add_mutually_exclusive_group(required=True)
    budget.add_argument('--remaining', type=int, metavar='СЕК', help='Остаток общего часа, от 0 до 3600 секунд')
    budget.add_argument('--endclock', metavar='ЧЧ:ММ', help='Местное время окончания зачёта, например 16:30')
    plan.add_argument('--state', type=Path, help='Каталог попыток и лучших ORDER')
    plan.add_argument('--answers', action='append', default=[], type=Path, help='Каталог готовых ответов')
    plan.add_argument('--busy', nargs=3, action='append', default=[], metavar=('ПК', 'ПОЛЕ', 'СЕК'),
                      help='Уже идущая попытка и оставшееся ей время')
    plan.add_argument('--failed', nargs=3, action='append', default=[], metavar=('ПК', 'ПОЛЕ', 'ЛИМИТ'),
                      help='Запомнить завершённую попытку без своевременного ответа')
    plan.add_argument('--allow-skip', action='store_true', help='Пропуск поля приносит ноль очков')
    plan.add_argument('--direct', action='store_true',
                      help='Первый ответ сразу с самым выгодным лимитом, без короткой страховочной попытки')
    plan.add_argument('--output', type=Path, help='Путь плана JSON, по умолчанию queue.json в каталоге сессии')
    args = parser.parse_args()
    try:
        if args.command == 'calibrate':
            from .calibration import calibrate
            calibrate(args, start)
        else:
            if args.endclock is not None:
                # Оба варианта срока отсчитываются от запуска команды, включая время загрузки планировщика.
                args.remaining = seconds_until_endclock(args.endclock, started_at)
            from .planning import plan_exam
            report = plan_exam(args, start)
            for row in report['rows']:
                if row['position'] == 1:
                    print(f"Команда для {row['host']} из корня проекта")
                    print(f'{Fore.CYAN}{solver_command(row['argv'])}{Fore.RESET}')
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        parser.exit(2, f'Ошибка: {exc}\n')


if __name__ == '__main__':
    main()
