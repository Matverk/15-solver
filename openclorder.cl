/* Порядок луча однозначен даже при одинаковых ключах: номер кандидата
   завершает каждый кортеж. Для зон номер означает позицию в порядке отбора. */
#define ORDER_GROUP_MAX 256
#define ORDER_SENTINEL 2147483647
#define HASH_ORDER 0
#define RANK_ORDER 1
#define ZONE_ORDER 2
#define SAME_COST 4

typedef struct {
    long rank;
    ulong hash;
    long cost;
    int index;
} candidate_key;

/* Читает ключ кандидата i в одном из трёх порядков из таблиц уровня. */
inline candidate_key make_key(global const long *ci, global const ulong *cu,
                              int stride, int mode, int i) {
    candidate_key v = {0, 0, 0, i};
    if (i == ORDER_SENTINEL) return v;
    if (mode == ZONE_ORDER) {
        v.rank = ci[11 * (size_t)stride + i];
        return v;
    }
    if ((mode & ~SAME_COST) == RANK_ORDER) v.rank = ci[5 * (size_t)stride + i];
    v.hash = cu[i];
    /* При одинаковых ценах gpubeam пропускает все сортировки по стоимости,
       включая невалидные слоты, у которых в C_G лежит LONG_MAX. */
    if (!(mode & SAME_COST)) v.cost = ci[4 * (size_t)stride + i];
    return v;
}

/* Строгое сравнение: у хешей приоритет C,G,i, у оценок R,G,C,i. */
inline int comes_before(candidate_key a, candidate_key b, int mode) {
    if (b.index == ORDER_SENTINEL || a.index == ORDER_SENTINEL)
        return a.index < b.index;
    if (a.rank != b.rank) return a.rank < b.rank;
    if ((mode & ~SAME_COST) == HASH_ORDER && a.hash != b.hash) return a.hash < b.hash;
    if (a.cost != b.cost) return a.cost < b.cost;
    if (a.hash != b.hash) return a.hash < b.hash;
    return a.index < b.index;
}

/* Каждая группа записывает отсортированную серию номеров в out. */
kernel void sort_chunks(global const long *ci, global const ulong *cu, global long *out,
                        int stride, int n, int mode) {
    local candidate_key keys[ORDER_GROUP_MAX];
    int lane = get_local_id(0), i = get_global_id(0), group_size = get_local_size(0);
    keys[lane] = make_key(ci, cu, stride, mode, i < n ? i : ORDER_SENTINEL);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int length = 2; length <= group_size; length *= 2) {
        for (int gap = length / 2; gap > 0; gap /= 2) {
            int other = lane ^ gap;
            if (lane < other) {
                candidate_key a = keys[lane], b = keys[other];
                int swap = (lane & length) ? comes_before(a, b, mode) : comes_before(b, a, mode);
                if (swap) {
                    keys[lane] = b;
                    keys[other] = a;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    if (i < n) out[i] = keys[lane].index;
}

/* Место элемента объединённой серии равно своему номеру плюс числу
   предшествующих ему элементов из другой серии. Все места различны. */
kernel void merge_chunks(global const long *ci, global const ulong *cu,
                         global const long *src, global long *dst,
                         int stride, int n, int width, int mode) {
    int i = get_global_id(0);
    if (i >= n) return;
    int start = (i / width) * width;
    int other = start ^ width;
    int lo = min(other, n), hi = min(other + width, n);
    int index = src[i];
    candidate_key key = make_key(ci, cu, stride, mode, index);
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        candidate_key probe = make_key(ci, cu, stride, mode, (int)src[mid]);
        if (comes_before(probe, key, mode)) lo = mid + 1;
        else hi = mid;
    }
    dst[min(start, other) + i - start + lo - min(other, n)] = index;
}

/* Локальная включающая сумма годных кандидатов; одна сумма на группу. */
kernel void scan_flags(global long *ci, global int *totals, int stride, int n) {
    local int tmp[ORDER_GROUP_MAX];
    int lane = get_local_id(0), i = get_global_id(0), group_size = get_local_size(0);
    tmp[lane] = i < n ? (int)ci[10 * (size_t)stride + i] : 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int gap = 1; gap < group_size; gap *= 2) {
        int val = lane >= gap ? tmp[lane-gap] : 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        tmp[lane] += val;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (i < n) ci[12 * (size_t)stride + i] = tmp[lane];
    if (lane == group_size-1) totals[get_group_id(0)] = tmp[lane];
}

/* За один блок превращает суммы групп в их начальные смещения. */
kernel void scan_totals(global int *totals, int n) {
    local int partial[ORDER_GROUP_MAX];
    int lane = get_local_id(0), group_size = get_local_size(0);
    int chunk = (n + group_size - 1) / group_size;
    int start = min(lane*chunk, n), end = min(start + chunk, n), sum = 0;
    for (int i = start; i < end; ++i) sum += totals[i];
    partial[lane] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int gap = 1; gap < group_size; gap *= 2) {
        int val = lane >= gap ? partial[lane-gap] : 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        partial[lane] += val;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    int offset = partial[lane] - sum;
    for (int i = start; i < end; ++i) {
        int current = totals[i];
        totals[i] = offset;
        offset += current;
    }
}

/* Прибавляет к включающей сумме число годных в предшествующих группах. */
kernel void add_totals(global long *ci, global const int *totals, int stride, int n) {
    int i = get_global_id(0);
    if (i < n) ci[12 * (size_t)stride + i] += totals[get_group_id(0)];
}
