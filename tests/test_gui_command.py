"""Команда для консоли использует параметры одиночного запуска и отдельный выход."""
import base64
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import defines as ud

try:
    from tools import run_gui as gui
except ModuleNotFoundError as exc:
    if exc.name not in ('tkinter', '_tkinter'):
        raise
    gui = None


@unittest.skipIf(gui is None, 'нет Tkinter')
class ConsoleCommandTests(unittest.TestCase):
    def test_auto_passes_only_requested_solver_options(self):
        opts = dict(force=True, seconds=100, workers=0)
        argv, env = gui.solve_command('in.txt', 'out.txt', opts, None)
        self.assertEqual(argv[2:], [ud.METHODS_SCRIPT, 'in.txt', 'out.txt', ud.TIME_LIM_ARG[0], '100',
                                    ud.PROC_NUM_ARG[0], '0', ud.FORCE_SOLVE_ARG[0]])
        self.assertFalse(env)
        text = gui.console_command(argv, env, windows=False)
        self.assertEqual(shlex.split(text), [*argv[:2], str(ud.ROOT / argv[2]), *argv[3:]])

    def test_console_roundtrip_from_other_directory_and_scoped_cuda_mask(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            script = base / "script $HOME [1] Joe's.py"
            script.write_text('import os,sys,json\nfrom pathlib import Path\n'
                              'Path(sys.argv[1]).write_text(json.dumps([os.environ["CUDA_VISIBLE_DEVICES"],sys.argv[2]]))',
                              encoding='utf-8')
            output = base / 'ответ $.json'
            tricky = "подстановка $(echo bad) ' “ ” ’ ‚ &! [0]"
            argv = [sys.executable, '-u', str(script), str(output), tricky]
            env = dict(CUDA_VISIBLE_DEVICES='GPU-123')
            bash = gui.console_command(argv, env, windows=False)
            self.assertEqual(shlex.split(bash), ['CUDA_VISIBLE_DEVICES=GPU-123', *argv])
            if os.name == 'nt':
                cmd = gui.console_command(argv, env, windows=True)
                cmd += "; if ($env:CUDA_VISIBLE_DEVICES -ne 'original') { exit 3 }; exit $LASTEXITCODE"
                encoded = base64.b64encode(cmd.encode('utf-16-le')).decode('ascii')
                shell = [shutil.which('powershell') or 'pwsh', '-NoProfile', '-NonInteractive', '-EncodedCommand', encoded]
            else:
                shell = ['/bin/sh', '-c', bash + ' && test "$CUDA_VISIBLE_DEVICES" = original']
            subprocess.run(shell, check=True, cwd=base, capture_output=True, timeout=15,
                           env={**os.environ, 'CUDA_VISIBLE_DEVICES': 'original'})
            self.assertEqual(json.loads(output.read_text()), ['GPU-123', tricky])

    def test_preview_follows_row_and_options_without_creating_answer_or_run(self):
        try:
            root = gui.tk.Tk()
        except gui.tk.TclError as exc:
            self.skipTest(f'Недоступен дисплей: {exc}')
        root.withdraw()
        self.addCleanup(root.destroy)
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(gui.RunWindow, 'detect'):
            base = Path(temp)
            app = gui.RunWindow(root, base / 'data')
            self.addCleanup(app.temp.cleanup)
            root.update()
            app.info = dict(devices=[dict(id='cpu', name='CPU'), dict(id='opencl:7:1', name='Radeon')],
                            workers=4, max_workers=8, signature='test')
            fields = [base / 'a.txt', base / 'поле №2.txt']
            app.add_paths(fields)
            def displayed():
                return app.command_text.get('1.0', 'end-1c')

            self.assertGreater(int(app.command_text.cget('height')), 1)
            self.assertEqual(str(app.command_text.cget('wrap')), 'word')
            self.assertIn('a.txt', displayed())
            first, second = app.queue.get_children()
            app.queue.selection_set(second)
            app.queue.focus(second)
            root.update()
            app.workers.set('2')
            app.seconds.set('250')
            app.force.set(False)
            app.device.set('Radeon')
            opts = dict(workers=2, seconds=250, force=False)
            def preview(i, path):
                args, env = gui.solve_command(path, app.console_outputs[i], opts, app.info['devices'][1],
                                              script=ud.MAIN_SCRIPT)
                return gui.console_command(args, env, windows=os.name == 'nt')
            self.assertEqual(displayed(), preview(second, fields[1]))
            with mock.patch.object(root, 'clipboard_clear'), mock.patch.object(root, 'clipboard_append') as copy:
                app.copy_button.invoke()
                copy.assert_called_once_with(displayed())
            self.assertEqual(list(app.data.iterdir()), [])
            app.seconds.set('abc')
            self.assertEqual(displayed(), '')
            self.assertTrue(app.copy_button.instate(['disabled']))
            app.seconds.set('250')
            # Очередь стартует с первого поля, команду можно смотреть у любой выделенной строки.
            with mock.patch.object(app, 'launch') as launch:
                app.start_runs()
            launched = launch.call_args.args[0]
            self.assertEqual(launched[2], ud.METHODS_SCRIPT)
            self.assertEqual(launched[3], str(fields[0]))
            self.assertEqual(launched[5:], [ud.TIME_LIM_ARG[0], '250', ud.PROC_NUM_ARG[0], '2', ud.OPENCL_ARG[0], '7:1'])
            self.assertEqual(displayed(), preview(second, fields[1]))
            app.queue.selection_set(first)
            root.update()
            self.assertEqual(displayed(), preview(first, fields[0]))
            self.assertNotEqual(Path(launched[4]), app.console_outputs[first])
            self.assertFalse(app.console_outputs[first].exists())
