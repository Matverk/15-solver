"""Аппаратная проверка OpenCL."""
import unittest
from unittest.mock import patch

import numpy as np
from tools import gpucheck

try:
    import openclbeam as oc
    import pyopencl as cl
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


@unittest.skipUnless(oc is not None and oc.available(), 'нет подходящего устройства OpenCL')
class OpenCLOrder(unittest.TestCase):
    """Сверяет с NumPy производственные сортировку и префиксную сумму на каждой доступной карте."""

    def test_candidate_order_and_scan(self):
        """Проверяет совпадающие ключи, крайние биты, разную ширину и смену стоимости."""
        for selector, vendor, name in oc.devices():
            with self.subTest(device=(selector, vendor, name)):
                self.check_device(selector)

    def check_device(self, selector):
        """Проверяет отдельный GPU selector без изменения выбора устройства решателя."""
        # Проверяем ядра, которые реально запускает Beam, без планировщика, оценок и дедлайнов.
        context, program = oc._program(selector)
        queue = cl.CommandQueue(context)
        kernels = {k.function_name: k for k in program.all_kernels()}
        counts = {'sort_chunks': 3, 'merge_chunks': 4, 'scan_flags': 2, 'scan_totals': 1, 'add_totals': 2}
        limits = [256, queue.device.max_work_item_sizes[0]]
        for name, count in counts.items():
            kernel = kernels[name]
            kernel.set_scalar_arg_dtypes([None] * (kernel.num_args - count) + [np.int32] * count)
            limits.append(kernel.get_work_group_info(cl.kernel_work_group_info.WORK_GROUP_SIZE, queue.device))
        group = 1 << (int(min(limits)).bit_length() - 1)
        n, stride = 3 * group + 20, 4 * group + 31
        limit = oc._rounded(n, group)
        rng = np.random.default_rng(9783)
        ci = np.zeros((13, stride), np.int64)
        ci[4] = rng.choice([-5, 0, 3, 2**62], stride)
        ci[5] = rng.choice([-2**62, 2, 3, 2**62], stride)
        ci[10] = rng.integers(0, 2, stride)
        ci[11] = rng.integers(0, 10, stride)
        cu = rng.choice(np.array([0, 2**64-1, 2**63, 3, 9], np.uint64), stride)
        flags = cl.mem_flags
        measures = cl.Buffer(context, flags.READ_WRITE | flags.COPY_HOST_PTR, hostbuf=ci)
        hashes = cl.Buffer(context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=cu)
        index = np.arange(n, dtype=np.int64)
        rank, cost, zone, hash_key = ci[5, :n], ci[4, :n], ci[11, :n], cu[:n]
        cases = ((oc.HASH_ORDER, (index, cost, hash_key)),
                 (oc.RANK_ORDER, (index, hash_key, cost, rank)),
                 (oc.ZONE_ORDER, (index, zone)),
                 (oc.SAME_COST | oc.HASH_ORDER, (index, hash_key)),
                 (oc.SAME_COST | oc.RANK_ORDER, (index, hash_key, rank)))
        for mode, keys in cases:
            with self.subTest(mode=mode):
                result = cl.Buffer(context, flags.READ_WRITE, index.nbytes)
                temporary = cl.Buffer(context, flags.READ_WRITE, index.nbytes)
                kernels['sort_chunks'](queue, (limit,), (group,), measures, hashes, result, stride, n, mode)
                run = group
                while run < n:
                    kernels['merge_chunks'](queue, (limit,), (group,), measures, hashes,
                                            result, temporary, stride, n, run, mode)
                    result, temporary = temporary, result
                    run *= 2
                actual = np.empty_like(index)
                cl.enqueue_copy(queue, actual, result)
                np.testing.assert_array_equal(actual, np.lexsort(keys))
        groups = limit // group
        totals = cl.Buffer(context, flags.READ_WRITE, groups * 4)
        kernels['scan_flags'](queue, (limit,), (group,), measures, totals, stride, n)
        kernels['scan_totals'](queue, (group,), (group,), totals, groups)
        kernels['add_totals'](queue, (limit,), (group,), measures, totals, stride, n)
        cl.enqueue_copy(queue, ci, measures)
        np.testing.assert_array_equal(ci[12, :n], np.cumsum(ci[10, :n]))
