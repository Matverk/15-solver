"""Показывает экспериментальный выбор C/осевого плана для входного файла, не запуская решение."""
import argparse
import json
import sys
from pathlib import Path

from .predict import select, working_prices


def main():
    """Читает стандартный вход решателя и выводит выбранный режим, рабочие цены и объяснение."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='Входной файл с исходным полем и ценами')
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from main import process_input_data
    field, costs, _ = process_input_data(args.input)
    decision = select(field, costs)
    result = dict(plan='средний (C)' if decision['mode'] == 'M' else 'осевой',
                  original_prices=list(map(int, costs)), working_prices=working_prices(costs, decision['mode']),
                  decision=decision, limitation='Экспериментальный выбор без гарантии лучшего F.')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
