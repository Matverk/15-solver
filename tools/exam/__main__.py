"""Команды калибровки ПК и построения очереди зачёта."""
import argparse
from pathlib import Path
import platform
import time


def main():
    """Читает параметры двух команд и сообщает ошибки ввода оператору."""
    start = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    cal = sub.add_parser('calibrate', help='Снять часовой профиль этого ПК')
    cal.add_argument('--name', default=platform.node(), help='Уникальное имя ПК')
    cal.add_argument('--output', type=Path, default=Path('profile.json'), help='Новый файл профиля')
    cal.add_argument('-mp', dest='workers', type=int, default=0, help='Работники, 0 — автоматический выбор')
    group = cal.add_mutually_exclusive_group()
    group.add_argument('--cpu', action='store_true', help='Только процессор')
    group.add_argument('--cuda', action='store_true', help='Требовать доступную физическую видеокарту CUDA')
    group.add_argument('--opencl', metavar='P:D', help='Платформа и устройство OpenCL')
    plan = sub.add_parser('plan', help='Распределить задачи на оставшееся время')
    plan.add_argument('inputs', type=Path, help='Каталог исходных полей')
    plan.add_argument('--profiles', nargs='+', required=True, type=Path, help='Профили разных ПК')
    plan.add_argument('--remaining', required=True, type=int, help='Остаток общего часа в секундах')
    plan.add_argument('--state', type=Path, help='Каталог попыток и лучших ORDER')
    plan.add_argument('--answers', action='append', default=[], type=Path, help='Каталог готовых ответов')
    plan.add_argument('--busy', nargs=3, action='append', default=[], metavar=('ПК', 'ПОЛЕ', 'СЕК'),
                      help='Уже идущая попытка и оставшееся ей время')
    plan.add_argument('--failed', nargs=3, action='append', default=[], metavar=('ПК', 'ПОЛЕ', 'ЛИМИТ'),
                      help='Запомнить завершённую попытку без своевременного ответа')
    plan.add_argument('--allow-skip', action='store_true', help='Пропуск поля приносит ноль очков')
    plan.add_argument('--output', type=Path, help='Путь плана JSON, по умолчанию queue.json в каталоге сессии')
    args = parser.parse_args()
    try:
        if args.command == 'calibrate':
            from .calibration import calibrate
            calibrate(args, start)
        else:
            from .planning import plan_exam
            plan_exam(args, start)
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        parser.exit(2, f'Ошибка: {exc}\n')


if __name__ == '__main__':
    main()
