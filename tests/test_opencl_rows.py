"""Проверка выделения и копирования строк луча между буферами OpenCL."""
import unittest
from unittest.mock import patch

import numpy as np

from tools import gpucheck

try:
    import openclbeam as oc
except ImportError:
    oc = None


@unittest.skipUnless(oc is not None and oc.available(), 'нет подходящего устройства OpenCL')
class OpenCLRows(unittest.TestCase):
    """Сверяет раскрывшийся на нескольких буферах луч с последовательностью родителей NumPy."""

    def test_rows_cross_buffer_boundaries(self):
        """Нечётное поле требует выравнивания строк, ширина 31 оставляет неполный последний буфер."""
        field = gpucheck.random_field(7, 5, np.random.default_rng(261113))
        costs = np.array([9, 2, 0, 3])
        options = dict(states=10**9, max_width=31, far=0.2, pull=0.5, even=True)
        reference = gpucheck.trace_backend('NumPy', None, field, costs, options, True, 25)
        self.assertEqual(max(map(len, reference[0])), options['max_width'])
        self.addCleanup(oc.select_device, oc._selector)
        reserve = oc.Beam._reserve_rows
        for selector, _, device in oc.devices():
            occupied = []

            def reserve_rows(beam, count):
                """Фиксирует фактическое выделение нескольких буферов по мере роста уровня."""
                reserve(beam, count)
                occupied.append((len(beam.state_buffers), beam.chunk_rows))

            with self.subTest(device=device), patch.object(oc.Beam, '_reserve_rows', reserve_rows):
                actual = gpucheck.trace_backend('OpenCL', selector, field, costs, options, True, 25)
                self.assertEqual(occupied[0][0], 1)
                self.assertGreater(max(parts for parts, _ in occupied), 1)
                self.assertLess(occupied[0][1], 31)
                gpucheck.compare_trace(reference, actual, device)
