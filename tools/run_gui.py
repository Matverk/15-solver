"""Окно очереди прогонов для Windows и Linux. Вычисления выполняет отдельный интерпретатор."""
from collections import deque
from datetime import datetime
import json
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from tkinter import filedialog, font as tkfont, messagebox, ttk
from uuid import uuid4

import defines as ud
from defines import ROOT
from tools.device_combo import DeviceCombobox
from tools.run_io import header_score, stop_tree, write_json


AUTO = 'Авто'
DATA = ROOT / 'measurements' / 'gui'
MONO_FONT = ('Consolas', 10)   # шрифт команды и журнала, если он установлен (обычно есть в Windows)


def mono_font(root):
    """Шрифт команды и журнала: MONO_FONT, если его семейство есть в системе, иначе базовый моноширинный шрифт Tk
    (TkFixedFont). В Linux Consolas обычно нет, и Tk подставил бы вместо него обычный, не моноширинный шрифт.
    Вход - корень Tk, выход - значение параметра font виджета"""
    family = MONO_FONT[0].lower()
    return MONO_FONT if any(name.lower() == family for name in tkfont.families(root)) else 'TkFixedFont'


def worker_python():
    """При двойном щелчке использует окружение клона, в терминале учитывает активное окружение."""
    python = Path(sys.executable)
    if sys.prefix == sys.base_prefix:
        local = ROOT / '.venv' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
        if local.is_file():
            return str(local)
    if os.name == 'nt' and python.name.lower() == 'pythonw.exe':
        python = python.with_name('python.exe')
    return str(python)


def read_settings(path):
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def dimensions(path):
    try:
        with path.open(encoding='utf-8-sig', errors='replace') as stream:
            for line in stream:
                parts = line.partition(ud.COMMENT)[0].upper().split()
                if ud.SIZE_LINE_KW in parts:
                    index = parts.index(ud.SIZE_LINE_KW) + 1
                    rows, cols = map(int, parts[index:index + 2])
                    return f'{rows}×{cols}'
    except (OSError, ValueError):
        pass
    return '—'


def solve_command(source, answer, settings, device, *, script=ud.METHODS_SCRIPT):
    args = [worker_python(), '-u', script, str(source), str(answer),
            ud.TIME_LIM_ARG[0], str(settings['seconds']), ud.PROC_NUM_ARG[0], str(settings['workers'])]
    if settings['force']:
        args.append(ud.FORCE_SOLVE_ARG[0])
    if device is None:
        return args, {}
    kind, _, selector = device['id'].partition(':')
    env = {}
    if kind == 'cpu':
        args.append(ud.CPU_SOLVE_ARG[0])
    elif kind == 'opencl':
        args.extend([ud.OPENCL_ARG[0], selector])
    elif kind == 'cuda':
        env['CUDA_VISIBLE_DEVICES'] = device['mask']
    return args, env


def powershell_arg(value, *, literal=False):
    if not literal and re.fullmatch(r'[-a-zA-Z0-9._:/]+', value):
        return value
    # PowerShell считает типографские одиночные кавычки ограничителями строки тоже.
    return "'" + re.sub("['‘’‚‛]", lambda match: "'" + match[0], value) + "'"


def console_command(args, env, *, windows):
    """Та же команда для вставки из любой папки. CUDA-маска действует только на этот запуск."""
    argv = [*args[:2], str(ROOT / args[2]), *args[3:]]
    mask = env.get('CUDA_VISIBLE_DEVICES')
    if windows:
        command = '& ' + ' '.join(map(powershell_arg, argv))
        if mask is not None:
            command = ('& { $oldMask = $env:CUDA_VISIBLE_DEVICES; try { $env:CUDA_VISIBLE_DEVICES = '
                       + powershell_arg(mask, literal=True) + '; ' + command
                       + ' } finally { $env:CUDA_VISIBLE_DEVICES = $oldMask } }')
        return command
    prefix = 'CUDA_VISIBLE_DEVICES=' + shlex.quote(mask) + ' ' if mask is not None else ''
    return prefix + shlex.join(argv)


class LoggedProcess:
    """Записывает вывод на диск и передаёт новые строки потоку Tk."""

    def __init__(self, args, log, env=None):
        flags = dict(creationflags=subprocess.CREATE_NO_WINDOW) if os.name == 'nt' else dict(start_new_session=True)
        self.output = SimpleQueue()
        self.gpu_used = False
        self.checked_order = False
        self.score = None
        self.error = ''
        self.stopping = False
        self.started = time.monotonic()
        self.elapsed = 0.0
        output = log.open('w', encoding='utf-8', buffering=1)
        try:
            self.proc = subprocess.Popen(args, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace',
                                         env={**os.environ, 'PYTHONUTF8': '1', 'PYTHONIOENCODING': 'utf-8',
                                              **(env or {})}, **flags)
        except BaseException:
            output.close()
            raise
        self.reader = threading.Thread(target=self.copy, args=(output,), daemon=True)
        self.reader.start()

    def copy(self, output):
        try:
            with output, self.proc.stdout as stream:
                for line in stream:
                    output.write(line)
                    self.output.put(line)
                    if ud.GPU_USED_MSG in line:
                        self.gpu_used = True
                    if ud.ORDER_VALID_MSG in line:
                        self.checked_order = True
                    if ud.FINAL_F_LABEL in line:
                        value = line.rsplit('=', 1)[-1].strip()
                        if value.removeprefix('-').isdecimal():
                            self.score = int(value)
        except (OSError, ValueError) as exc:
            self.error = str(exc)
            self.output.put(self.error + '\n')
            stop_tree(self.proc)
        finally:
            self.proc.wait()
            self.elapsed = time.monotonic() - self.started

    def read_output(self):
        """Возвращает очередную порцию текста, чтобы отрисовка не задерживала события окна."""
        lines, size = [], 0
        while size < 64 * 1024:
            try:
                line = self.output.get_nowait()
            except Empty:
                break
            lines.append(line)
            size += len(line)
        return ''.join(lines)

    def cancel(self):
        if self.stopping:
            return
        self.stopping = True

        def halt():
            try:
                stop_tree(self.proc)
            except OSError as exc:
                self.error = f'Ошибка остановки: {exc}'
                self.output.put(self.error + '\n')
                self.stopping = False

        threading.Thread(target=halt, daemon=True).start()


class RunWindow:
    def __init__(self, root, data_dir=DATA):
        self.root, self.data = root, data_dir
        self.data.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix='15-devices-')
        self.saved = read_settings(self.data / 'settings.json')
        self.profile = read_settings(self.data / 'hardware.json')
        self.info = {}
        self.paths = {}
        self.console_outputs = {}
        self.job = self.folder = None
        self.pending = deque()
        self.cancelled = False
        self.seconds = tk.StringVar(value=str(self.saved.get('seconds', ud.GUI_TIME_LIMIT)))
        self.workers = tk.StringVar(value=str(self.saved.get('workers', AUTO)))
        self.force = tk.BooleanVar(value=self.saved.get('force', True))
        self.device = tk.StringVar(value=AUTO)
        self.status = tk.StringVar(value='Определение устройств…')
        root.title(f'Решатель пятнашек ({ud.PROGRAM_VERSION}-{ud.solver_digest(15)})')
        root.geometry('850x700')
        root.minsize(850, 470)
        page = ttk.Frame(root, padding=6)
        page.pack(fill='both', expand=True)
        device_row = ttk.Frame(page)
        device_row.pack(fill='x', pady=(0, 6))
        ttk.Label(device_row, text='Устройство').pack(side='left', padx=(0, 6))
        self.device_box = DeviceCombobox(device_row, textvariable=self.device, state='readonly', values=[AUTO])
        self.device_box.pack(side='left', fill='x', expand=True)
        settings = ttk.Frame(page)
        settings.pack(fill='x')
        limit = ttk.Entry(settings, textvariable=self.seconds, width=8)
        count = ttk.Entry(settings, textvariable=self.workers, width=6)
        for title, control in [('Предел времени решения одного поля, с', limit), ('Число параллельных процессов', count)]:
            ttk.Label(settings, text=title).pack(side='left', padx=(0, 4))
            control.pack(side='left', padx=(0, 12))
        force = ttk.Checkbutton(settings, text='Полная сборка поля', variable=self.force)
        force.pack(side='left')
        actions = ttk.Frame(page)
        actions.pack(fill='x', pady=(12, 6))
        self.controls = [self.device_box, limit, count, force]
        for title, command in [('Добавить из набора…', self.catalog), ('Добавить из файла…', self.files), ('Убрать поле', self.remove),
                               ('Пуск очереди!', self.start_runs), ('Тест производительности', self.start_test)]:
            button = ttk.Button(actions, text=title, command=command)
            button.pack(side='left', padx=(0, 5))
            self.controls.append(button)
        self.stop_button = ttk.Button(actions, text='Стоп', command=self.stop)
        self.stop_button.pack(side='left')
        ttk.Button(actions, text='Папка результатов', command=self.open_folder).pack(side='right')

        panes = ttk.Panedwindow(page, orient='vertical')
        panes.pack(fill='both', expand=True)
        self.tabs = ttk.Notebook(panes)
        panes.add(self.tabs, weight=3)
        self.queue_tab = ttk.Frame(self.tabs)
        self.test_tab = ttk.Frame(self.tabs)
        self.tabs.add(self.queue_tab, text='Очередь')
        self.tabs.add(self.test_tab, text='Тест производительности')
        commands = ttk.Frame(self.queue_tab, padding=5)
        commands.pack(side='bottom', fill='x')
        shell = 'PowerShell' if os.name == 'nt' else 'Bash'
        ttk.Label(commands, text=f'Команда {ud.MAIN_SCRIPT} для {shell} · отдельный файл ответа').pack(anchor='w')
        self.copy_button = ttk.Button(commands, text='Копировать', command=self.copy_command)
        self.copy_button.pack(side='right', padx=(5, 0))
        self.copy_button.state(['disabled'])
        mono = mono_font(root)
        self.command_text = tk.Text(commands, height=3, width=1, wrap='word', state='disabled',
                                    font=mono, exportselection=False)
        command_scroll = ttk.Scrollbar(commands, command=self.command_text.yview)
        self.command_text.configure(yscrollcommand=command_scroll.set)
        command_scroll.pack(side='right', fill='y')
        self.command_text.pack(fill='x', expand=True)
        self.queue = self.table(self.queue_tab, [('Файл', 175), ('Размер', 65), ('Режим', 200),
                                                 ('Состояние', 140), ('F', 85), ('Время, с', 75)])
        self.queue.bind('<<TreeviewSelect>>', self.refresh_command)
        for variable in (self.seconds, self.workers, self.force, self.device):
            variable.trace_add('write', self.refresh_command)
        test_hint = 'Рекомендации по скорости луча. Для прогона устройство можно выбрать вверху'
        ttk.Label(self.test_tab, padding=5, text=test_hint).pack(anchor='w')
        self.test = self.table(self.test_tab, [('Файл', 135), ('Размер', 65), ('Устройство', 225),
                                               ('мс/уровень', 85), ('Уровни', 55), ('Выбор', 210)])
        log_frame = ttk.Frame(panes)
        panes.add(log_frame, weight=2)
        ttk.Label(log_frame, textvariable=self.status, anchor='w').grid(row=0, column=0, columnspan=2, sticky='ew')
        self.console = tk.Text(log_frame, height=20, width=1, wrap='none', state='disabled',
                               font=mono)
        self.console.bind('<Button-1>', lambda event: event.widget.focus_set())
        self.console.bind('<Control-KeyPress>', self.copy_log_selection)
        vertical = ttk.Scrollbar(log_frame, command=self.console.yview)
        horizontal = ttk.Scrollbar(log_frame, orient='horizontal', command=self.console.xview)
        self.console.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        self.console.grid(row=1, column=0, sticky='nsew')
        vertical.grid(row=1, column=1, sticky='ns')
        horizontal.grid(row=2, column=0, sticky='ew')
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(1, weight=1)
        self.root.protocol('WM_DELETE_WINDOW', self.close)
        self.root.after_idle(self.detect)

    @staticmethod
    def table(parent, columns):
        frame = ttk.Frame(parent)
        frame.pack(fill='both', expand=True)
        tree = ttk.Treeview(frame, columns=[name for name, _ in columns], show='headings', selectmode='extended')
        for name, width in columns:
            tree.heading(name, text=name)
            tree.column(name, width=width, minwidth=45)
        scroll = ttk.Scrollbar(frame, command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y')
        tree.pack(fill='both', expand=True)
        return tree

    def lock(self, active):
        for control in self.controls:
            control.state(['disabled'] if active else ['!disabled'])
        self.stop_button.state(['!disabled'] if active else ['disabled'])

    @staticmethod
    def copy_log_selection(event):
        # В русской раскладке Tk на Windows может передать «??» вместо имени клавиши.
        if (event.keysym.lower() in ('c', 'cyrillic_es', 'u0441', 'u0421')
                or (os.name == 'nt' and event.keycode == ord('C'))):
            event.widget.event_generate('<<Copy>>')
            return 'break'

    @staticmethod
    def write_text(widget, text, *, append=False):
        follow = append and widget.yview()[1] >= 1.0
        widget.configure(state='normal')
        if not append:
            widget.delete('1.0', 'end')
        widget.insert('end', text)
        widget.configure(state='disabled')
        if follow:
            widget.yview_moveto(1)
        elif not append:
            widget.yview_moveto(0)
            widget.xview_moveto(0)

    def launch(self, args, log, title, finished, env=None):
        self.lock(True)
        self.status.set(title)
        try:
            self.job = LoggedProcess(args, log, env)
        except OSError as exc:
            self.job = None
            self.lock(False)
            self.status.set(f'Ошибка запуска: {exc}')
            finished(None)
            return

        def poll():
            job = self.job
            exited = job.proc.poll() is not None and not job.reader.is_alive()
            text = job.read_output()
            if text:
                self.write_text(self.console, text, append=True)
            elapsed = int(time.monotonic() - job.started)
            action = 'Остановка' if job.stopping else title
            self.status.set(f'{action} · {elapsed // 60}:{elapsed % 60:02d}')
            if not job.output.empty():
                self.root.after(10, poll)
                return
            if not exited:
                self.root.after(200, poll)
                return
            self.job = None
            self.lock(False)
            finished(job)

        self.root.after(100, poll)

    def detect(self):
        folder = Path(self.temp.name)
        target = folder / 'devices.json'

        def ready(job):
            self.info = read_settings(target)
            if not self.info.get('devices'):
                self.status.set('Не удалось определить устройства. Проверьте зависимости Python и журнал ниже')
                return
            devices = self.info['devices']
            self.device_box['values'] = [AUTO, *(d['name'] for d in devices)]
            previous = self.saved.get('device') if self.saved.get('signature') == self.info['signature'] else None
            choice = next((d for d in devices if d['id'] == previous), None)
            self.device.set(choice['name'] if choice else AUTO)
            self.status.set('Доступны: ' + ', '.join(d['name'] for d in devices))
            self.write_text(self.console, '\n'.join(self.info['warnings']))
            if self.profile.get('signature') == self.info['signature']:
                self.show_profile(self.profile)

        self.launch([worker_python(), '-m', 'tools.hardware', 'devices', str(target)], folder / 'detect.log',
                    'Определение CPU, CUDA и OpenCL', ready)

    def catalog(self):
        dialog = tk.Toplevel(self.root)
        dialog.title('Поля из репозитория')
        dialog.geometry('620x420')
        dialog.transient(self.root)
        tree = self.table(dialog, [('Поле', 156), ('Размер', 75), ('Набор', 240)])
        by_id = {}
        for p in sorted((ROOT / 'benchmarks').rglob('*.txt')):
            size = dimensions(p)
            if size != '—':
                by_id[tree.insert('', 'end', values=(p.name, size, p.parent.relative_to(ROOT / 'benchmarks')))] = p

        def add(*_):
            self.add_paths([by_id[i] for i in tree.selection()])

        ttk.Button(dialog, text='Добавить в очередь', command=add).pack(pady=5)
        tree.bind('<Double-1>', add)
        dialog.grab_set()

    def files(self):
        names = filedialog.askopenfilenames(parent=self.root, title='Выберите поля',
                                            initialdir=ROOT / 'benchmarks', filetypes=[('Поля', '*.txt'), ('Все', '*')])
        self.add_paths(map(Path, names))

    def add_paths(self, paths):
        for path in paths:
            path = path.resolve()
            if path not in self.paths.values():
                iid = self.queue.insert('', 'end', values=(path.name, dimensions(path), '', 'Готово к запуску', '', ''))
                self.paths[iid] = path
        if self.paths and not self.queue.selection():
            first = next(iter(self.paths))
            self.queue.selection_set(first)
            self.queue.focus(first)
        self.refresh_command()
        self.tabs.select(self.queue_tab)

    def remove(self):
        for iid in self.queue.selection():
            self.queue.delete(iid)
            del self.paths[iid]
            self.console_outputs.pop(iid, None)
        self.refresh_command()

    def options(self):
        if not self.info:
            raise ValueError('Для запуска установите зависимости решателя и откройте окно заново')
        try:
            seconds = int(self.seconds.get())
            count = 0 if self.workers.get() == AUTO else int(self.workers.get())
            if seconds < 0 or not 0 <= count <= self.info['max_workers']:
                raise ValueError
        except ValueError:
            raise ValueError(f"Введите целые секунды ≥ 0 и число работников от 1 до {self.info['max_workers']}, "
                             'Авто или 0 (тоже автовыбор)')
        device = next((d for d in self.info['devices'] if d['name'] == self.device.get()), None)
        settings = dict(seconds=seconds, workers=count, force=self.force.get())
        return settings, device

    def refresh_command(self, *_):
        selected = self.queue.selection()
        focus = self.queue.focus()
        iid = focus if focus in selected else next(iter(selected), None)
        command = ''
        if iid in self.paths:
            try:
                options, device = self.options()
            except ValueError:
                pass
            else:
                source = self.paths[iid]
                answer = self.console_outputs.get(iid)
                if answer is None or answer.exists():
                    answer = self.data / f'console-{uuid4().hex[:12]}-{source.stem[:48]}{ud.GUI_ANSWER_SUFFIX}'
                    self.console_outputs[iid] = answer
                args, env = solve_command(source, answer, options, device, script=ud.MAIN_SCRIPT)
                command = console_command(args, env, windows=os.name == 'nt')
        if self.command_text.get('1.0', 'end-1c') != command:
            self.write_text(self.command_text, command)
        self.copy_button.state(['!disabled'] if command else ['disabled'])

    def copy_command(self):
        self.refresh_command()
        command = self.command_text.get('1.0', 'end-1c')
        if command:
            self.root.clipboard_clear()
            self.root.clipboard_append(command)

    def prepare(self, label):
        try:
            self.settings, self.run_device = self.options()
            write_json(self.data / 'settings.json', {**self.settings, 'workers': self.workers.get(),
                       'device': self.run_device['id'] if self.run_device else None, 'signature': self.info['signature']})
            self.folder = Path(tempfile.mkdtemp(prefix=datetime.now().strftime(f'%Y%m%d-%H%M%S-{label}-'), dir=self.data))
        except (ValueError, OSError) as exc:
            messagebox.showerror('Параметры запуска', str(exc), parent=self.root)
            return False
        self.cancelled = False
        self.write_text(self.console, '')
        return True

    def start_test(self):
        if not self.prepare('test'):
            return
        self.tabs.select(self.test_tab)
        request, result = self.folder / 'request.json', self.folder / 'hardware.json'
        try:
            write_json(request, dict(settings=self.settings, paths=list(map(str, self.paths.values()))))
        except OSError as exc:
            self.status.set(f'Не удалось сохранить параметры теста: {exc}')
            return

        def complete(job):
            report = read_settings(result)
            if report:
                self.show_profile(report)
            if self.cancelled:
                self.status.set('Тест остановлен')
            elif job and job.proc.returncode == 0 and report.get('signature') == self.info['signature']:
                self.profile = report
                try:
                    write_json(self.data / 'hardware.json', report)
                except OSError as exc:
                    self.status.set(f'Отчёт в папке результатов. Ошибка сохранения настроек: {exc}')
                    return
                self.status.set(f"Тест завершён · ширина {report['width']} · медиана {report['repeats']} проб")
            else:
                self.status.set('Ошибка теста или изменился состав устройств. Подробности в журнале')

        self.test.delete(*self.test.get_children())
        self.launch([worker_python(), '-u', '-m', 'tools.hardware', 'test', str(result), str(request)],
                    self.folder / 'hardware.log', 'Тест производительности', complete)

    def show_profile(self, report):
        self.test.delete(*self.test.get_children())
        names = {d['id']: d['name'] for d in report['devices']}
        for row in report['fields']:
            shape = '×'.join(map(str, row.get('shape', [])))
            for key, sample in (row['samples'] or {row['choice']: {}}).items():
                note = sample.get('error') or (row['note'] if row['choice'] == key or not row['choice'] else '')
                value = f"{sample['ms']:.3f}" if 'ms' in sample else '—'
                self.test.insert('', 'end', values=(row['name'], shape, names.get(key, '—'), value,
                                                    sample.get('levels', '—'), note))

    def start_runs(self):
        if not self.paths:
            self.status.set('Добавьте поля в очередь')
            return
        if not self.prepare('run'):
            return
        self.tabs.select(self.queue_tab)
        self.pending = deque(enumerate(self.paths, 1))
        self.results = [dict(input=str(path), status='В очереди') for path in self.paths.values()]
        try:
            self.save_results()
        except OSError as exc:
            self.pending.clear()
            self.status.set(f'Не удалось открыть серию: {exc}')
            return
        for iid in self.paths:
            self.queue.item(iid, values=(self.paths[iid].name, dimensions(self.paths[iid]), '', 'В очереди', '', ''))
        self.next_run()

    def save_results(self):
        write_json(self.folder / 'results.json', dict(settings=self.settings, fields=self.results))

    def next_run(self):
        if not self.pending:
            self.lock(False)
            self.status.set('Очередь остановлена' if self.cancelled else 'Очередь завершена')
            return
        index, iid = self.pending.popleft()
        path = self.paths[iid]
        stem = f'{index:03d}-{path.stem}'
        log = self.folder / (stem + '.log')
        part = self.folder / (stem + '.part.txt')
        answer = self.folder / (stem + ud.GUI_ANSWER_SUFFIX)
        self.queue.set(iid, 'Состояние', 'Решается')
        self.queue.see(iid)

        def complete(job):
            score = None
            state = 'Ошибка'
            elapsed = job.elapsed if job else 0
            if self.cancelled:
                state = 'Остановлено'
            elif job and job.proc.returncode == 0 and not job.error:
                try:
                    if part.is_file():
                        score = header_score(part)
                        if score is not None:
                            part.replace(answer)
                            state = 'Готово · ' + ('GPU' if job.gpu_used else 'CPU')
                    elif job.checked_order and job.score is not None:
                        state, score = f'{ud.ORDER_BLOCK_KW} проверен', job.score
                except (OSError, ValueError) as exc:
                    state, score = f'Ошибка сохранения: {exc}', None
            self.queue.set(iid, 'Состояние', state)
            self.queue.set(iid, 'F', score if score is not None else '—')
            self.queue.set(iid, 'Время, с', f'{elapsed:.1f}')
            self.results[index-1].update(device=device['name'] if device else AUTO, device_id=device['id'] if device else None,
                                         status=state, F=score, gpu_used=bool(job and job.gpu_used), elapsed_s=elapsed,
                                         log=log.name, answer=answer.name if answer.is_file() else None)
            try:
                self.save_results()
            except OSError as exc:
                self.stop()
                self.status.set(f'Не удалось сохранить итоги: {exc}')
                return
            self.lock(True)
            self.root.after_idle(self.next_run)

        device = self.run_device
        self.queue.set(iid, 'Режим', device['name'] if device else AUTO)
        args, env = solve_command(path, part, self.settings, device)
        limit = f" · лимит {self.settings['seconds']} с" if self.settings['seconds'] else ''
        title = f'{index} из {len(self.paths)} · {path.name}{limit}'
        self.launch(args, log, title, complete, env)

    def stop(self):
        self.cancelled = True
        for index, iid in self.pending:
            self.queue.set(iid, 'Состояние', 'Отменено')
            self.results[index-1]['status'] = 'Отменено'
        if self.pending and not self.job:
            try:
                self.save_results()
            except OSError as exc:
                self.status.set(f'Не удалось сохранить итоги: {exc}')
        self.pending.clear()
        if self.job:
            self.job.cancel()

    def close(self):
        if self.job:
            if not messagebox.askyesno('Закрыть окно', 'Остановить текущую задачу и закрыть окно?', parent=self.root):
                return
            self.stop()
            # Дать обработчику завершения закрыть журнал и записать статус прерванного поля.
            self.root.after(250, self.finish_close)
        else:
            self.finish_close()

    def finish_close(self):
        if self.job:
            self.root.after(100, self.finish_close)
            return
        self.temp.cleanup()
        self.root.destroy()

    def open_folder(self):
        folder = self.folder or self.data
        if os.name == 'nt':
            os.startfile(folder)
        else:
            try:
                subprocess.Popen(['open' if sys.platform == 'darwin' else 'xdg-open', str(folder)])
            except OSError as exc:
                self.status.set(f'{folder} · {exc}')


def main():
    root = tk.Tk()
    RunWindow(root)
    root.mainloop()
