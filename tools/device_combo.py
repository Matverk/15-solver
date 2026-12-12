"""Ширина списка устройств по фактическим размерам элементов Tk."""
from tkinter import ttk


class DeviceCombobox(ttk.Combobox):
    def __init__(self, parent, **options):
        super().__init__(parent, style='Device.TCombobox', postcommand=self._fit_popup, **options)

    def _fit_popup(self):
        if self.tk.call('tk', 'windowingsystem') == 'aqua':
            return  # Tk на macOS использует системное меню.
        # На Windows и X11 ttk открывает Listbox во всплывающем окне шириной с поле.
        # Нулевая ширина Listbox запрашивает место для самой длинной строки с его текущим шрифтом.
        popup = str(self.tk.call('ttk::combobox::PopdownWindow', self._w))
        frame = popup + '.f'
        items = frame + '.l'
        self.tk.call(items, 'configure', '-width', 0)
        self.tk.call('ttk::combobox::ConfigureListbox', self._w)
        self.update_idletasks()
        needed = int(self.tk.call('winfo', 'reqwidth', popup))
        width = self.winfo_width()
        popup_width = max(width, min(needed, self.winfo_screenwidth()))
        left = self.winfo_rootx()
        screen_left = self.winfo_vrootx()
        screen_right = screen_left + self.winfo_vrootwidth()
        dx = 0
        if screen_left <= left < screen_right:
            dx = max(screen_left - left, min(0, screen_right - left - popup_width))
        ttk.Style(self).configure('Device.TCombobox', postoffset=(dx, 0, popup_width - width, 0))

        # Сверхдлинное имя, не помещающееся даже на экран, доступно целиком при прокрутке.
        scroll = frame + '.hscroll'
        exists = self.tk.getboolean(self.tk.call('winfo', 'exists', scroll))
        if needed > popup_width:
            if not exists:
                self.tk.call('ttk::scrollbar', scroll, '-orient', 'horizontal', '-command', (items, 'xview'))
                self.tk.call(items, 'configure', '-xscrollcommand', (scroll, 'set'))
            self.tk.call('grid', scroll, '-row', 1, '-column', 0, '-sticky', 'ew')
        elif exists:
            self.tk.call('grid', 'remove', scroll)
        self.tk.call(items, 'xview', 'moveto', 0)
