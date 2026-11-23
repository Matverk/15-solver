"""Проверка порядка квот на границах отрезков и в неполном последнем отрезке."""
import unittest

import numpy as np

import solver as sv

try:
    import openclbeam as oc
except ImportError:
    oc = None


class ZoneCounts(unittest.TestCase):
    """Сопоставляет аппаратный отбор с независимым порядковым номером каждого годного места."""

    def setUp(self):
        """Создаёт длинные серии одной зоны и рассеянные места других зон."""
        self.width = 1499
        self.n = 3 * self.width - 13
        self.bins = 47
        rng = np.random.default_rng(2581)
        self.zones = rng.integers(0, self.bins, self.n, dtype=np.int64)
        self.zones[815:1307] = 3
        self.zones[2301:3210:2] = 3
        self.zones[::7] = np.iinfo(np.int64).max

    def arrays(self):
        """Возвращает входные строки кандидатов и отдельную эталонную маску по переданной квоте."""
        ci = np.zeros((13, 3*self.width), np.int64)
        ci[11, :self.n] = self.zones
        ci[10, :self.n] = self.zones < self.bins
        return ci

    def expected(self, cap):
        """Считает число более ранних годных мест каждой зоны последовательным проходом."""
        counts = [0]*self.bins
        kept = np.zeros(self.n, np.int64)
        for i, z in enumerate(self.zones):
            if z < self.bins:
                kept[i] = counts[z] < cap
                counts[z] += 1
        return kept

    def test_cuda(self):
        """Проверяет настоящие ядра CUDA, включая остаток квоты 0 и квоту выше размера зоны."""
        g = sv.gpubeam
        if g is None or not g.available() or g.SIM:
            self.skipTest('Требуется физическая CUDA')
        segments = (self.n+g.ZONE_SEGMENT-1)//g.ZONE_SEGMENT
        for cap in (1, 42, 300, 10000):
            ci = g.xp.asarray(self.arrays())
            hist = g.xp.empty((segments, self.bins), np.int32)
            g.k_zone_hist[segments, g.TPB](g._dev(ci), g._dev(hist), self.n)
            g.k_zone_allow[1, g.TPB](g._dev(hist), segments, cap)
            g.k_zone_filter[segments, g.TPB](g._dev(ci), g._dev(hist), self.n)
            np.testing.assert_array_equal(g.xp.asnumpy(ci[10, :self.n]), self.expected(cap))

    @unittest.skipUnless(oc is not None and oc.available(), 'нет подходящего устройства OpenCL')
    def test_opencl(self):
        """Применяет те же квоты на каждой доступной карте OpenCL."""
        for selector, _, _ in oc.devices():
            ctx, program = oc._program(selector)
            cl = oc.cl
            queue = cl.CommandQueue(ctx)
            kernels = {k.function_name: k for k in program.all_kernels()}
            group = min(128, queue.device.max_work_group_size)
            segments = (self.n+oc.ZONE_SEGMENT-1)//oc.ZONE_SEGMENT
            hist = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, segments*self.bins*4)
            for cap in (1, 42, 300, 10000):
                ci = self.arrays()
                buf = cl.Buffer(ctx, cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR, hostbuf=ci)
                dims = tuple(map(np.int32, (self.bins, self.n, self.width)))
                kernels['k_zone_hist'](queue, (segments*group,), (group,), buf, hist, *dims)
                kernels['k_zone_allow'](queue, (group,), (group,), hist, np.int32(self.bins), np.int32(segments), np.int32(cap))
                kernels['k_zone_filter'](queue, (segments*group,), (group,), buf, hist, *dims)
                cl.enqueue_copy(queue, ci, buf)
                np.testing.assert_array_equal(ci[10, :self.n], self.expected(cap))
