import sys
import numpy as np
import defines as usrdef


def process_input_data(in_fpath):
    """Парсит входные данные из файла"""
    state = usrdef.parser_state.BLOCK_AWAIT
    init_field = []
    rows, cols = 0, 0
    init_costs = []
    init_order = []

    def raise_invalid_input(l):
        raise ValueError(f'Неверный формат входа в строке: \'{' '.join(l)}\'')

    processed_blocks = []
    with open(in_fpath) as fin:
        for line in fin:
            line = line.upper().partition(usrdef.COMMENT)[0].strip().split()
            print(f'{state} {line}')
            for word_idx, word in enumerate(line):
                # print(f'{state} {word}')
                try:
                    if state == usrdef.parser_state.BLOCK_AWAIT:
                        if word == usrdef.DATA_BLOCK_KW:
                            state = usrdef.parser_state.DATA
                        elif word == usrdef.COST_BLOCK_KW:
                            state = usrdef.parser_state.COST
                        elif word == usrdef.ORDER_BLOCK_KW:
                            state = usrdef.parser_state.ORDER
                        else:
                            raise_invalid_input(line)
                    elif state == usrdef.parser_state.DATA:
                        if word != usrdef.SIZE_LINE_KW:
                            raise_invalid_input(word)
                        else:
                            state = usrdef.parser_state.SIZE
                    elif state == usrdef.parser_state.SIZE:
                        int_val_cnt = word_idx-1
                        if int_val_cnt == 0:
                            rows = int(word)
                        elif int_val_cnt == 1:
                            cols = int(word)
                        else:
                            raise_invalid_input(line)
                        if int_val_cnt >= 1:
                            state = usrdef.parser_state.FIELD
                    elif state == usrdef.parser_state.FIELD:
                        if not word_idx:
                            numbers_cnt = [i for i in map(
                                lambda s: s.isdigit() or s == usrdef.EMPTY_CELL_KW, line)].count(1)
                            if len(line) < cols or abs(numbers_cnt-len(line)) > 1:
                                raise_invalid_input(line)
                        if word.isdigit():
                            init_field.append(int(word))
                            if word_idx >= cols:
                                raise_invalid_input(line)
                        elif word == usrdef.EMPTY_CELL_KW:
                            init_field.append(usrdef.EMPTY_CELL_VALUE)
                    elif state == usrdef.parser_state.COST:
                        if not word_idx:
                            numbers_cnt = [i for i in map(
                                lambda s: s.isdigit(), line)].count(1)
                            if numbers_cnt != 4 and word != usrdef.BLOCK_END:
                                raise_invalid_input(line)
                        if word.isdigit():
                            init_costs.append(int(word))
                    elif state == usrdef.parser_state.ORDER:
                        if word_idx == 0 and word.isdigit():
                            init_order.append([int(word), ''])
                        elif word_idx == 1 and word in usrdef.DIRS_ORDER:
                            init_order[-1][1] = word
                        elif word != usrdef.BLOCK_END:
                            raise_invalid_input(line)

                    if word.find(usrdef.BLOCK_END) != -1:
                        if state not in processed_blocks:
                            processed_blocks.append(state)
                        else:
                            raise_invalid_input(line)
                        state = usrdef.parser_state.BLOCK_AWAIT
                except:
                    raise_invalid_input(line)
        if rows*cols != len(init_field):
            raise ValueError('Неправильный размер поля')
        else:
            init_field = np.array(init_field, dtype=int).reshape(rows, cols)
        if len(init_costs) != 4:
            init_costs = [1 for i in range(4)]
        init_costs = np.array(init_costs)
        init_order = np.array(init_order)
    return init_field, init_costs, init_order


def writeout_result(out_fpath):
    """Выгружает решение в файл"""

    return


if __name__ == '__main__':
    if len(sys.argv) > 2:
        input_fpath, output_fpath = sys.argv[1], sys.argv[2]
        print(f'Исходный файл: {input_fpath}')
        print(f'Результат будет в {output_fpath}\n')
        field, costs, order = process_input_data(input_fpath)
        print(field, costs, order)
    else:
        raise ValueError(
            "\nИспользование:\n<python exec> <файл .py> <входной файл> <выходной файл>")
