"""Быстрая проверка интеграции без больших бенчмарков и настоящей CUDA.

Запуск из любой папки: python tools/check_smoke.py
Полный набор: python -m unittest discover tests
"""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))

TESTS = [
    'test_checker',
    'test_solver.TestSolve.test_answer_method',
    'test_solver.TestSolve.test_already_solved',
    'test_solver.TestSolve.test_slide_10',
    'test_solver.TestSolve.test_line_boards',
    'test_solver.TestBeam.test_adapt_speed',
    'test_solver.TestBeam.test_out_of_line',
    'test_solver.TestBeam.test_line_memo',
    'test_solver.TestBeam.test_code_set',
    'test_solver.TestRounds.test_sweep_target',
    'test_solver.TestExactSearch.test_fewer_tiles_bound',
    'test_solver.TestProgress.test_full_solve_bounds',
    'test_solver.TestProgress.test_shared_tables',
    'test_solver.TestProgress.test_console_file',
    'test_solver.TestProgress.test_console_terminal',
    'test_solver.TestBigVariants.test_plan',
    'test_solver.TestBigVariants.test_method_name',
    'test_solver.TestBigVariants.test_gpu_plan',
    'test_solver.TestBigVariants.test_gpu_branch_policies',
    'test_solver.TestBigVariants.test_gpu_until_budget',
    'test_solver.TestBigVariants.test_gpu_reach',
    'test_solver.TestBigVariants.test_edge_rounds_pay',
    'test_solver.TestBigVariants.test_spread_rounds_pay',
    'test_solver.TestBigVariants.test_worker_count',
    'test_solver.TestBigVariants.test_physical_cores',
    'test_force',
    'test_batch',
]


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromNames(TESTS)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(not result.wasSuccessful())
