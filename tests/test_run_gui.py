"""Проверки аппаратного выбора и одиночной очереди без требования наличия видеокарты."""
import contextlib
import io
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

import numpy as np
import defines as ud
from tools import hardware
try:
    from tools import run_gui
except ModuleNotFoundError as exc:
    if exc.name not in ('tkinter', '_tkinter'):
        raise
    run_gui = None


SETTINGS = dict(seconds=ud.GUI_TIME_LIMIT, workers=8, force=True)
CPU = dict(id='cpu', name='CPU')
CL = dict(id='opencl:4:2', name='OpenCL Radeon', maxline=128)
CUDA = dict(id='cuda:1', name='CUDA', mask='GPU-abcd')


class HardwareTests(unittest.TestCase):
    def test_timing_excludes_initial_fill_and_compilation(self):
        def sample(backend, selector, field, costs, options, force, levels, *, level_times):
            if level_times is not None:
                # Первые уровни дороги, затем каждый уровень занимает 2 мс.
                level_times.extend([1000.] * hardware.FILL_LEVELS
                                   + [1000. + .002*i for i in range(1, hardware.SAMPLE_LEVELS + 1)])
            return [], ([], None, None), 999.0
        with mock.patch.object(hardware.gpucheck, 'trace_backend', side_effect=sample) as trace:
            _, timing = hardware.timed_trace(CPU, None, None, {}, True, None)
        self.assertIsNone(trace.call_args_list[0].kwargs['level_times'])
        self.assertEqual(timing['levels'], hardware.SAMPLE_LEVELS)
        self.assertAlmostEqual(timing['ms'], 2.)

    def test_cpu_only_plan_never_starts_a_probe(self):
        with mock.patch.object(hardware, 'timed_trace') as trace:
            small = hardware.test_field(hardware.EXAMPLES[0], [CPU, CL], SETTINGS)
        self.assertEqual(small['choice'], 'cpu')
        self.assertFalse(small['samples'])
        trace.assert_not_called()

    def test_failed_gpu_trace_excluded_from_choice(self):
        with mock.patch.object(hardware, 'timed_trace', side_effect=[
                ('reference', dict(ms=40., levels=48)), ValueError('родители отличаются')]) as trace, \
                contextlib.redirect_stdout(io.StringIO()):
            row = hardware.test_field(hardware.EXAMPLES[1], [CPU, CL], SETTINGS)
        self.assertEqual(trace.call_args.args[-1], 'reference')
        self.assertEqual(row['choice'], 'cpu')
        self.assertIn('родители', row['samples'][CL['id']]['error'])

    def test_discovery_without_cuda_keeps_supported_opencl(self):
        opencl = mock.Mock(MAXLINE=128)
        opencl.devices.return_value = [('4:2', 'AMD', 'Radeon')]
        opencl._device.return_value.driver_version = '123'
        with mock.patch.object(hardware.solver, 'gpubeam', None), mock.patch.dict('sys.modules', openclbeam=opencl):
            devices = hardware.inventory()['devices']
        self.assertEqual([d['id'] for d in devices], ['cpu', 'opencl:4:2'])


@unittest.skipIf(run_gui is None, 'нет Tkinter')
class LauncherTests(unittest.TestCase):
    def test_mono_font_falls_back_to_fixed_without_consolas(self):
        # Семейство ищется без учёта регистра; без него (обычно Linux) - базовый моноширинный шрифт Tk.
        with mock.patch.object(run_gui.tkfont, 'families', return_value=('DejaVu Sans', 'consolas')):
            self.assertEqual(run_gui.mono_font(None), run_gui.MONO_FONT)
        with mock.patch.object(run_gui.tkfont, 'families', return_value=('DejaVu Sans', 'DejaVu Sans Mono')):
            self.assertEqual(run_gui.mono_font(None), 'TkFixedFont')

    def test_command_and_log_stay_fixed_width_without_consolas(self):
        try:
            root = run_gui.tk.Tk()
        except run_gui.tk.TclError as exc:
            self.skipTest(f'Недоступен дисплей: {exc}')
        self.addCleanup(root.destroy)
        root.attributes('-alpha', 0)
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(run_gui.RunWindow, 'detect'), \
                mock.patch.object(run_gui.tkfont, 'families', return_value=('DejaVu Sans',)):
            app = run_gui.RunWindow(root, Path(temp))
            self.addCleanup(app.temp.cleanup)
            for widget in (app.command_text, app.console):
                self.assertEqual(widget.cget('font'), 'TkFixedFont')
                self.assertTrue(root.tk.getboolean(root.tk.call('font', 'metrics', widget.cget('font'), '-fixed')))

    def test_ctrl_c_copies_only_selected_log_text(self):
        try:
            root = run_gui.tk.Tk()
        except run_gui.tk.TclError as exc:
            self.skipTest(f'Недоступен дисплей: {exc}')
        self.addCleanup(root.destroy)
        root.attributes('-alpha', 0)
        # Перехватываем запись из Tk, чтобы тест не менял системный буфер обмена.
        clipboard = mock.Mock(return_value='')
        root.tk.createcommand('clipboard', clipboard)
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(run_gui.RunWindow, 'detect'):
            app = run_gui.RunWindow(root, Path(temp))
            self.addCleanup(app.temp.cleanup)
            log = app.console
            app.write_text(log, 'до: первая\nвторая, после\n')
            root.update()
            root.focus_force()
            app.queue.focus_set()
            x1, y1, _, h1 = log.bbox('1.4')
            x2, y2, _, h2 = log.bbox('2.6')
            log.event_generate('<ButtonPress-1>', x=x1, y=y1 + h1 // 2)
            log.event_generate('<B1-Motion>', x=x2, y=y2 + h2 // 2)
            log.event_generate('<ButtonRelease-1>', x=x2, y=y2 + h2 // 2)
            self.assertIs(root.focus_get(), log)
            app.write_text(log, 'новая строка\n', append=True)
            key = {'keycode': ord('C')} if root.tk.call('tk', 'windowingsystem') == 'win32' else {'keysym': 'c'}
            log.event_generate('<Control-KeyPress>', **key)
            self.assertEqual([call.args[-1] for call in clipboard.call_args_list if call.args[0] == 'append'],
                             ['первая\nвторая'])
            clipboard.reset_mock()
            log.tag_remove('sel', '1.0', 'end')
            log.event_generate('<Control-KeyPress>', **key)
            clipboard.assert_not_called()

    def test_log_scroll_preserves_long_lines_and_reading_position(self):
        try:
            root = run_gui.tk.Tk()
        except run_gui.tk.TclError as exc:
            self.skipTest(f'Недоступен дисплей: {exc}')
        self.addCleanup(root.destroy)
        root.attributes('-alpha', 0)
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(run_gui.RunWindow, 'detect'):
            app = run_gui.RunWindow(root, Path(temp))
            self.addCleanup(app.temp.cleanup)
            root.geometry('740x470')
            root.update()
            log = app.console
            self.assertTrue(root.tk.getboolean(root.tk.call('font', 'metrics', log.cget('font'), '-fixed')))
            text = '  Длинная строка ' + 'ф'*700 + '\n\n' + ''.join(f'Строка {n}\n' for n in range(100))
            app.write_text(log, text, append=True)
            root.update()
            self.assertEqual(log.get('1.0', 'end-1c'), text)
            log.yview_moveto(0)
            root.update()
            self.assertLess(log.xview()[1], 1)
            top = log.index('@0,0')
            app.write_text(log, 'Получены новые данные\n', append=True)
            root.update()
            self.assertEqual(log.index('@0,0'), top)
            self.assertLess(log.yview()[1], 1)
            log.yview_moveto(1)
            app.write_text(log, 'Конец вывода\n', append=True)
            root.update()
            self.assertEqual(log.yview()[1], 1.0)

    def test_window_runs_both_inputs_once_and_saves_independent_answers(self):
        try:
            root = run_gui.tk.Tk()
        except run_gui.tk.TclError as exc:
            self.skipTest(f'Недоступен дисплей: {exc}')
        root.withdraw()
        self.addCleanup(root.destroy)
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(run_gui.RunWindow, 'detect'):
            base = Path(temp)
            app = run_gui.RunWindow(root, base / 'reports')
            self.addCleanup(app.temp.cleanup)
            root.update()
            app.info = dict(devices=[CPU, CL], workers=1, max_workers=8, signature='test')
            for name, bottom in [('a', (4, ud.EMPTY_CELL_VALUE, 5)), ('b', (ud.EMPTY_CELL_VALUE, 4, 5))]:
                folder = base / name
                folder.mkdir()
                path = folder / 'поле.txt'
                hardware.solver_main.writeout_result(path, 0, np.array([(1, 2, 3), bottom]), [1]*len(ud.DIRS_ORDER_KWS), [])
                app.add_paths([path, path])
            # Даже совпадающий с полями и опциями отчёт не должен добавлять --opencl к запуску «Авто».
            app.profile = dict(signature='test', settings=app.options()[0], workers_at_test=1,
                               fields=[dict(sha256=hardware.input_hash(p), choice=CL['id']) for p in app.paths.values()])
            app.start_runs()
            self.addCleanup(app.stop)
            until = time.monotonic() + 40
            while app.status.get() != 'Очередь завершена' and time.monotonic() < until:
                root.update()
                time.sleep(.02)
            output = app.console.get('1.0', 'end-1c')
            self.assertEqual(app.status.get(), 'Очередь завершена', output)
            rows = run_gui.read_settings(app.folder / 'results.json')['fields']
            self.assertEqual(output, ''.join((app.folder / r['log']).read_text(encoding='utf-8') for r in rows))
            self.assertTrue(all(r['device_id'] is None for r in rows))
            self.assertEqual([r['F'] for r in rows], [5*ud.TILE_REWARD - n for n in (1, 2)])
            self.assertNotEqual(rows[0]['answer'], rows[1]['answer'])
            self.assertTrue(all((app.folder / r['answer']).is_file() for r in rows))

    @mock.patch.multiple(ud, TIME_LIM_ARG=('--limit',), PROC_NUM_ARG=('--workers',), FORCE_SOLVE_ARG=('--full',),
                         CPU_SOLVE_ARG=('--cpu-only',), OPENCL_ARG=('--device',))
    def test_command_for_each_discovered_device(self):
        for device, flags, env in [(CPU, [ud.CPU_SOLVE_ARG[0]], {}), (CL, [ud.OPENCL_ARG[0], '4:2'], {}),
                                   (CUDA, [], {'CUDA_VISIBLE_DEVICES': 'GPU-abcd'})]:
            with self.subTest(device=device['id']):
                cmd, actual_env = run_gui.solve_command('мой вход.txt', 'мой ответ.txt', SETTINGS, device)
                self.assertEqual(cmd[2:], [ud.METHODS_SCRIPT, 'мой вход.txt', 'мой ответ.txt', ud.TIME_LIM_ARG[0],
                                           str(ud.GUI_TIME_LIMIT), ud.PROC_NUM_ARG[0], '8', ud.FORCE_SOLVE_ARG[0], *flags])
                self.assertEqual(actual_env, env)
        cmd, _ = run_gui.solve_command('in', 'out', {**SETTINGS, 'force': False}, CPU)
        self.assertNotIn(ud.FORCE_SOLVE_ARG[0], cmd)

    def test_log_separates_advertised_device_from_actual_use(self):
        for message, used in [('Доступна видеокарта OpenCL', False),
                              (ud.GPU_USED_MSG, True)]:
            with self.subTest(message=message), tempfile.TemporaryDirectory() as tmp:
                log = Path(tmp) / 'methods.log'
                score = ud.TILE_REWARD * 2 - 4
                script = f'print({message!r}); print("{ud.FINAL_F_LABEL} {ud.TILE_REWARD} * 2 - 4 = {score}")'
                job = run_gui.LoggedProcess([run_gui.worker_python(), '-c', script], log)
                job.reader.join(15)
                self.assertEqual(job.proc.wait(timeout=5), 0)
                self.assertEqual((job.gpu_used, job.score), (used, score))
                self.assertIn(message, log.read_text(encoding='utf-8'))
