import sys
import numpy as np


def process_input_data(in_fpath):
    """Парсит входные данные из файла"""

    return


def writeout_result():
    """Выгружает решение в файл"""

    return


if __name__ == '__main__':
    if len(sys.argv) > 2:
        input_fpath, output_fpath = sys.argv[1], sys.argv[2]
        print(f'Исходный файл: {input_fpath}')
        print(f'Результат будет в {output_fpath}')
    else:
        raise ValueError(
            "\nИспользование:\n<python exec> <файл .py> <входной файл> <выходной файл>")
