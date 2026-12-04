"""Недоступная или сломанная CUDA не должна давать успешную GPU-проверку."""
from contextlib import redirect_stdout
import io
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from main import pop_opencl, report_gpu_usage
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
                self.assertEqual(output.getvalue().count('Видеокарта используется для решения этого поля'), int(active))
                self.assertEqual('Поле решено без поиска на видеокарте' in output.getvalue(), not active and not simulated)
                self.assertIsNone(sv.gpu_started)

    def test_missing_cuda_fails_before_search(self):
        with mock.patch.object(gpucheck.sv, 'gpubeam', None), mock.patch.object(gpucheck.sv, 'beam') as beam:
            with self.assertRaisesRegex(RuntimeError, 'CUDA недоступна'):
                gpucheck.run(self.field, self.costs, True)
            beam.assert_not_called()

    def test_opencl_selector_is_valid_and_unique(self):
        """Индексы платформы и устройства задаются явно, независимо от порядка остальных аргументов."""
        for option in (['--opencl=1:2'], ['--opencl', '1:2']):
            args = ['input.txt', *option, '-f']
            self.assertEqual(pop_opencl(args), '1:2')
            self.assertEqual(args, ['input.txt', '-f'])
        for args in (['--opencl'], ['--opencl', '0'], ['--opencl=-1:0'], ['--opencl=0:0', '--opencl', '1:0']):
            with self.subTest(args=args), self.assertRaises(ValueError):
                pop_opencl(args)

    def test_opencl_start_is_reported_with_selected_device(self):
        """Событие первого уровня отображает имя именно запрошенной карты при двух доступных устройствах."""
        sv = gpucheck.sv
        selected = mock.Mock(SIM=False, device_name=lambda: 'Тестовая Radeon')
        output = io.StringIO()
        with mock.patch.object(sv, 'opencl_device', '1:0'), mock.patch.object(sv, '_opencl_backend', return_value=selected), \
                redirect_stdout(output), report_gpu_usage(True):
            sv.gpu_started.set()
        self.assertIn('Видеокарта используется для решения этого поля (OpenCL 1:0, Тестовая Radeon)', output.getvalue())

    def test_pool_forwards_device_without_gpu_context(self):
        """В spawn передаётся простой идентификатор, контекст видеокарты остаётся локальным для работника."""
        sv = gpucheck.sv
        with mock.patch.object(sv, 'opencl_device', '1:0'), mock.patch.object(sv, 'ProcessPoolExecutor') as pool:
            sv._pool(2)
            self.assertEqual(pool.call_args.kwargs['initargs'][-1], '1:0')
        with mock.patch.multiple(sv, opencl_device=None, workers=None, GPU_BEAM=False, progress=None,
                                 _force=False, gpu_started=None, deadline=None), mock.patch.object(sv, '_opencl_backend') as build:
            sv._quiet(True, True, None, '1:0')
            self.assertEqual(sv.opencl_device, '1:0')
            build.assert_not_called()
            sv.gpu_backend()
            build.assert_called_once_with('1:0')

    def test_compare_skips_only_unavailable_cuda(self):
        """Сверка на ПК без CUDA идёт по NumPy, Numba и OpenCL, а доступная CUDA остаётся в списке."""
        sv = gpucheck.sv
        args = SimpleNamespace(opencl=['1:0'], seed=1, levels=1, cases='0')
        selected = mock.Mock(device_name=lambda: 'Тестовая Radeon')
        trace = ([], ([], [], []), 0.0)
        for cuda, expected in ((None, ['NumPy', 'Numba', 'OpenCL']),
                               (mock.Mock(available=lambda: False), ['NumPy', 'Numba', 'OpenCL']),
                               (mock.Mock(available=lambda: True), ['NumPy', 'Numba', 'CUDA', 'OpenCL'])):
            output = io.StringIO()
            with self.subTest(expected=expected), redirect_stdout(output), \
                    mock.patch.object(sv, 'gpubeam', cuda), mock.patch.object(sv, '_opencl_backend', return_value=selected), \
                    mock.patch.object(gpucheck, 'trace_backend', return_value=trace) as traced:
                gpucheck.compare_devices(args)
            self.assertEqual([call.args[0] for call in traced.call_args_list], expected)
            self.assertEqual(traced.call_args_list[-1].args[1], '1:0')
            self.assertEqual('CUDA недоступна' in output.getvalue(), 'CUDA' not in expected)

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
