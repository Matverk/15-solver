"""Проверки аппаратной пробы после переноса на актуальный план способов."""
import unittest
from unittest.mock import patch

import numpy as np

import defines as ud
from tools import hardware


class ProbePlanTests(unittest.TestCase):
    def test_probe_uses_original_costs_for_the_plan_and_working_costs_for_reach(self):
        source = ud.ROOT / 'benchmarks/cases/20x20_seed17_3-7-11-2.txt'
        field, file_costs, _ = hardware.solver_main.process_input_data(source)
        settings = dict(workers=8, seconds=ud.GUI_TIME_LIMIT, force=False)
        equal_costs = np.ones_like(file_costs)
        options = hardware.beam_options(field, equal_costs, equal_costs, settings)
        self.assertIn('far', options)
        directions = len(ud.DIRS_ORDER_KWS)
        working = np.full(directions, (sum(map(int, file_costs)) + directions // 2) // directions)
        options = hardware.beam_options(field, file_costs, working, settings)
        self.assertEqual(options['reach'], round(max(hardware.solver.REACH_STEPS) / int(working[0])))

    def test_failed_probe_restores_mode_gpu_and_plan_executor(self):
        sv = hardware.solver
        field, prices, _ = hardware.solver_main.process_input_data(hardware.EXAMPLES[0])
        force, ready, execute = sv._force, sv.gpu_ready, sv._run_candidate_plan
        with patch.object(sv, '_solve_candidates', side_effect=ValueError('bad input')):
            with self.assertRaisesRegex(ValueError, 'bad input'):
                hardware.beam_options(field, prices, prices, dict(workers=8, seconds=ud.GUI_TIME_LIMIT, force=not force))
        self.assertIs(sv._force, force)
        self.assertIs(sv.gpu_ready, ready)
        self.assertIs(sv._run_candidate_plan, execute)
