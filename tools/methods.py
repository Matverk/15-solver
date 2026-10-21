"""main.py с выводом F каждого способа решения (не только лучшего): какие способы что дали в пределе времени.
Аргументы - те же, что у main.py.
    python tools/methods.py in88.txt out88.txt [--cpu] [-t 1800]"""
import os
import runpy
import sys
import time
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, root)
import solver as sv

start = time.monotonic()
candidates = sv._solve_candidates


def report(field, costs, *args, **kwargs):
    found = candidates(field, costs, *args, **kwargs)
    scored = sorted(((sv._score(field, costs, moves), name) for moves, name in found if moves is not None),
                    reverse=True)
    print(f'\n[СПОСОБЫ] к {time.monotonic() - start:.0f} с дали решения ({len(scored)}):', flush=True)
    for value, name in scored:
        print(f'[СПОСОБЫ] F = {value}: {name}', flush=True)
    return found


if __name__ == '__main__':   # процессы способов решения (spawn) загружают этот файл не как __main__
    sv._solve_candidates = report
    sys.argv = [os.path.join(root, 'main.py')] + sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name='__main__')
