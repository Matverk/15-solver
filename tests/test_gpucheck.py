"""Недоступная или сломанная CUDA не должна давать успешную GPU-проверку."""
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from tools import gpucheck


class GPUCheckBackend(unittest.TestCase):
    def setUp(self):
        self.field = np.array([[1, 2], [-1, 3]])
        self.costs = np.ones(4, dtype=int)
        self.settings = gpucheck.sv.GPU_BEAM, gpucheck.sv.GPU_BEAM_MIN_WIDTH
        self.addCleanup(self.restore)

    def restore(self):
        gpucheck.sv.GPU_BEAM, gpucheck.sv.GPU_BEAM_MIN_WIDTH = self.settings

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
