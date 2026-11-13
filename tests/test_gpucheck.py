"""Недоступная или сломанная CUDA не должна давать успешную GPU-проверку."""
from contextlib import redirect_stdout
import io
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from main import report_gpu_usage
from tools import gpucheck


class GPUCheckBackend(unittest.TestCase):
    def setUp(self):
        self.field = np.array([[1, 2], [-1, 3]])
        self.costs = np.ones(4, dtype=int)
        self.settings = gpucheck.sv.GPU_BEAM, gpucheck.sv.GPU_BEAM_MIN_WIDTH
        self.addCleanup(self.restore)

    def restore(self):
        gpucheck.sv.GPU_BEAM, gpucheck.sv.GPU_BEAM_MIN_WIDTH = self.settings

    def test_cli_reports_only_completed_hardware_batch(self):
        """Только непустая пачка реальной CUDA даёт одно подтверждение для двух поисков того же поля."""
        sv = gpucheck.sv
        for simulated, steps, width, active in ((False, 1, 32, True), (False, 0, 32, False),
                                               (False, 1, 1, False), (True, 1, 32, False)):
            output = io.StringIO()
            backend = mock.Mock(SIM=simulated, MAXLINE=128)
            backend.Beam.return_value.run.return_value = (steps, True, np.zeros((steps, 1), int), [1] * steps)
            backend.Beam.return_value.best.return_value = (0, 0, 0, 0)
            with self.subTest(simulated=simulated, steps=steps, width=width), redirect_stdout(output), \
                    mock.patch.multiple(sv, gpubeam=backend, GPU_BEAM=True, GPU_BEAM_MIN_WIDTH=2, deadline=None):
                with report_gpu_usage(True):
                    for _ in range(2):
                        sv.beam(sv.Board(self.field, self.costs), gpu=True, states=1000, max_width=width)
                self.assertEqual(backend.Beam.return_value.run.call_count, 2 if width > 1 else 0)
                self.assertEqual(output.getvalue().count('Видеокарта используется для решения этого поля.'), int(active))
                self.assertEqual('Поле решено без поиска на видеокарте.' in output.getvalue(), not active and not simulated)
                self.assertIsNone(sv.gpu_started)

    def test_missing_cuda_fails_before_search(self):
        with mock.patch.object(gpucheck.sv, 'gpubeam', None), mock.patch.object(gpucheck.sv, 'beam') as beam:
            with self.assertRaisesRegex(RuntimeError, 'CUDA недоступна'):
                gpucheck.run(self.field, self.costs, True)
            beam.assert_not_called()

    def test_fallback_does_not_count_as_gpu_check(self):
        backend = SimpleNamespace(available=lambda: True, SIM=False, Beam=SimpleNamespace(run=lambda *_: (1,)))
        original = backend.Beam.run
        with mock.patch.object(gpucheck.sv, 'gpubeam', backend), mock.patch.object(gpucheck.sv, 'beam'):
            with self.assertRaisesRegex(RuntimeError, 'GPU-поиск не выполнен'):
                gpucheck.run(self.field, self.costs, True)
        self.assertIs(backend.Beam.run, original)

    def test_simulator_is_named_and_completed_batch_is_required(self):
        backend = SimpleNamespace(available=lambda: True, SIM=True, Beam=SimpleNamespace(run=lambda *_: (2,)))
        with mock.patch.object(gpucheck.sv, 'gpubeam', backend):
            self.assertEqual(gpucheck.require_backend(), 'симулятор CUDA')
            with mock.patch.object(gpucheck.sv, 'beam', side_effect=lambda *a, **k: backend.Beam.run(None, 2)):
                moves, elapsed = gpucheck.run(self.field, self.costs, True)
            self.assertEqual(moves, [])
            self.assertGreaterEqual(elapsed, 0)

    def test_gpu_error_after_success_also_rejects_fallback(self):
        calls = iter(((1,), RuntimeError('сбой CUDA')))

        def batch(*args):
            result = next(calls)
            if isinstance(result, Exception):
                raise result
            return result

        backend = SimpleNamespace(available=lambda: True, SIM=False, Beam=SimpleNamespace(run=batch))

        def fallback(*args, **kwargs):
            backend.Beam.run(None, 1)
            try:
                backend.Beam.run(None, 1)
            except RuntimeError:
                pass

        with mock.patch.object(gpucheck.sv, 'gpubeam', backend), mock.patch.object(gpucheck.sv, 'beam', fallback):
            with self.assertRaisesRegex(RuntimeError, 'завершился ошибкой'):
                gpucheck.run(self.field, self.costs, True)
