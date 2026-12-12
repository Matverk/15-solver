"""Проверки ширины уже открытого системного списка Tk."""
import unittest

try:
    import tkinter as tk
    from tools.device_combo import DeviceCombobox
except ImportError:
    tk = None


@unittest.skipIf(tk is None, 'нет Tkinter')
class DeviceListTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f'Нет графического дисплея: {exc}')
        self.addCleanup(self.root.destroy)
        if self.root.tk.call('tk', 'windowingsystem') == 'aqua':
            self.skipTest('Системное меню macOS')
        self.root.attributes('-alpha', 0)
        self.root.geometry('160x120+40+40')
        self.combo = DeviceCombobox(self.root, height=2, state='readonly')
        self.combo.pack(fill='x')
        self.root.update()
        self.tcl = self.root.tk.call
        self.popup = str(self.tcl('ttk::combobox::PopdownWindow', str(self.combo)))
        self.tcl('wm', 'attributes', self.popup, '-alpha', 0)
        self.items = self.popup + '.f.l'

    def post(self):
        self.tcl('ttk::combobox::Post', str(self.combo))
        self.root.update()

    def test_long_name_visible_after_resize_and_rediscovery(self):
        self.combo['values'] = ('Авто', 'Процессор', 'OpenCL 2:1 · АМД Radeon RX 7900 XTX — длинное название')
        self.post()
        width = int(self.tcl('winfo', 'width', self.popup))
        self.assertGreater(width, self.combo.winfo_width())
        self.assertEqual(self.tcl(self.items, 'xview'), (0.0, 1.0))
        self.tcl('ttk::combobox::Unpost', str(self.combo))
        self.root.geometry(f'{width + 50}x120+40+40')
        self.combo['values'] = ('Авто', 'CPU')
        self.root.update()
        self.post()
        self.assertEqual(int(self.tcl('winfo', 'width', self.popup)), self.combo.winfo_width())
        self.assertEqual(self.tcl(self.items, 'xview'), (0.0, 1.0))

    def test_name_wider_than_screen_can_scroll_to_end(self):
        self.combo['values'] = ('Авто', 'Широкое имя видеокарты ' * 128)
        self.post()
        self.assertTrue(self.tcl('winfo', 'ismapped', self.popup + '.f.hscroll'))
        self.assertLess(self.tcl(self.items, 'xview')[1], 1)
        self.tcl(self.items, 'xview', 'moveto', 1)
        self.assertEqual(self.tcl(self.items, 'xview')[1], 1)
