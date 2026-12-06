/* Один уровень лучевого поиска. Форматы буферов, порядок кандидатов и
   кодирование ссылок совпадают с gpubeam.py и beamprefix.py. Величины
   width и n — выделенная ширина и число рассматриваемых кандидатов:
   при изменении ширины шаг строки буфера остаётся прежним. */
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable
#pragma OPENCL EXTENSION cl_khr_int64_extended_atomics : enable
#pragma OPENCL FP_CONTRACT OFF

enum { SIZE, LEVEL, BEST_H, BEST_G, BEST_LEVEL, BEST_I, CUR, DONE, STEPS, TAKEN, NCOPY, LIMIT };
/* Слот 12 зарезервирован; квота зоны передаётся ядру отдельно. */
enum { P_ROWS, P_COLS, P_CU, P_CD, P_CL, P_CR, P_UNIT, P_EVEN, P_SHIFT,
       P_MEMO_SHIFT, P_PULL, P_BLANK, P_OFFS=13, P_STEP=17, P_N=21, P_REACH, P_PREFIX };
enum { HOME_R, HOME_C, CELL_R, CELL_C, ZONE };
enum { C_LINK, C_J, C_K, C_H, C_G, C_R, C_CF, C_SX, C_SY, C_M, C_OK, C_ZK, C_CUM };
enum { S_Z, S_REVERSE, S_H, S_G, S_SX, S_SY, S_M, S_ROW };
enum { W_SEL, W_FIRST, W_USED, W_COPY, W_FREE, W_CL, W_NEW_ROW, W_LINK };

#define AT(buf, stride, row, col) ((buf)[(size_t)(row) * (stride) + (col)])
#define CAND(buf, row, col) AT(buf, max(4, 3 * width), row, col)
#define STATE(buf, row, col) AT(buf, width, row, col)
#define GEO(row, col) AT(geo, cells, row, col)
#define MAX_LINE 128
#define GROUP_CAP 256
#define ZONE_SEGMENT 1024
#define ZONE_BINS 2048

/* OpenCL ограничивает размер одного буфера отдельно от объёма памяти карты.
   Каждый отрезок хранит целое число строк S; подстановка остальных буферов
   сохраняет быстрый путь первой строки адресного пространства. */
#define EXTRA_BUFFERS __global ushort *s1, __global ushort *s2, __global ushort *s3, \
                      __global ushort *s4, __global ushort *s5, __global ushort *s6, __global ushort *s7
#define STATE_BUFFERS S, s1, s2, s3, s4, s5, s6, s7

/* Адрес начала физической строки row с шагом stride элементов ushort.
   Хост гарантирует, что все доступные строки помещаются в восемь отрезков. */
inline __global ushort *board_row(int row, int stride, int rows_per_chunk,
                                  __global ushort *S, EXTRA_BUFFERS) {
    if (row < rows_per_chunk)
        return S + (size_t)row * stride;
    uint segment = (uint)row / (uint)rows_per_chunk;
    __global ushort *chunk;
    switch (segment) {
        case 1: chunk = s1; break;
        case 2: chunk = s2; break;
        case 3: chunk = s3; break;
        case 4: chunk = s4; break;
        case 5: chunk = s5; break;
        case 6: chunk = s6; break;
        default: chunk = s7; break;
    }
    return chunk + (size_t)(row - segment * rows_per_chunk) * stride;
}

/* Таблица посещённых расположений тоже делится на части: для широкого луча она
   занимает 4–8 ГиБ. Четырёх частей хватает, если один буфер может занимать
   не меньше четверти памяти карты, как требует OpenCL 1.2. */
#define EXTRA_TABLES __global ulong *t1, __global ulong *t2, __global ulong *t3
#define TABLE_BUFFERS tables, t1, t2, t3

/* Адрес места slot: таблицы двух поколений идут подряд, в каждой части 1 << part_bits мест.
   Неразделённая таблица целиком лежит в первой части. */
inline __global ulong *table_slot(size_t slot, int part_bits, __global ulong *tables, EXTRA_TABLES) {
    size_t part = slot >> part_bits;
    if (part == 0)
        return tables + slot;
    __global ulong *rest = part == 1 ? t1 : part == 2 ? t2 : t3;
    return rest + (slot & (((size_t)1 << part_bits) - 1));
}

/* Вклад фишки tile в клетке q в хеш доски из cells клеток по модулю 2^64. */
inline ulong zob(int q, int tile, int cells) {
    return (((ulong)q * cells + tile) * 0x9E3779B97F4A7C15UL
            + 0x632BE59BD9B4E019UL) * 0xBF58476D1CE4E5B9UL;
}

/* Перемешивает хеш перед выбором первой позиции открытой адресации. */
inline ulong mix_hash(ulong value) {
    value = (value ^ (value >> 33)) * 0xFF51AFD7ED558CCDUL;
    value = (value ^ (value >> 33)) * 0xC4CEB9FE1A85EC53UL;
    return value ^ (value >> 33);
}

/* Возвращает стоимость расстояния tile от q до цели с заданными весами. */
inline long tile_distance(int tile, int q, __global const long *geo, int cells,
                          __global const long *prm, __global const double *fprm) {
    long dr = GEO(HOME_R, tile) - GEO(CELL_R, q);
    long dc = GEO(HOME_C, tile) - GEO(CELL_C, q);
    long d = (dr > 0 ? dr * prm[P_CD] : -dr * prm[P_CU])
           + (dc > 0 ? dc * prm[P_CR] : -dc * prm[P_CL]);
    if (prm[P_REACH] > 0)
        return min(d, prm[P_REACH]);
    if (fprm[0] != 0) {
        double x = (double)d / (double)prm[P_UNIT];
        d += convert_long_rte(fprm[1] * (x * x));
    }
    return d;
}

/* Ищет key в поколении с первым местом first; пустой слот завершает линейное пробирование. */
inline int seen(size_t first, ulong key, uint shift, int part_bits, __global ulong *tables, EXTRA_TABLES) {
    size_t mask = ((size_t)1 << (64 - shift)) - 1;
    for (size_t i = key >> shift; ; i = (i + 1) & mask) {
        ulong t = *table_slot(first + i, part_bits, TABLE_BUFFERS);
        if (t == key) return 1;
        if (t == 0) return 0;
    }
}

/* Число конфликтующих фишек линии после замены позиции pos на put:
   свои фишки за вычетом наибольшей возрастающей подпоследовательности. */
inline int conflicts(__global const ushort *board, int stride, int length,
                     int line, int pos, int put, __global const long *geo,
                     int cells, int axis, int cross_axis, int blank) {
    uchar tails[MAX_LINE];
    int own = 0, used = 0;
    for (int x = 0; x < length; ++x) {
        int tile = x == pos ? put : board[x * stride];
        if (tile == blank || GEO(axis, tile) != line) continue;
        ++own;
        int value = GEO(cross_axis, tile);
        int lo = 0, hi = used;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (tails[mid] < value) lo = mid + 1;
            else hi = mid;
        }
        tails[lo] = value;
        if (lo == used) ++used;
    }
    return own - used;
}

/* Проверяет достижение цели и срок стагнации; переключает поколение хешей. */
__kernel void k_begin(__global long *info, int stall, int generation) {
    if (get_global_id(0) || info[DONE]) return;
    if (info[BEST_H] <= 0 || info[LEVEL] - info[BEST_LEVEL] > stall)
        info[DONE] = 1;
    else if (info[LEVEL] > 0 && info[LEVEL] % generation == 0)
        info[CUR] = 1 - info[CUR];
}

/* Четыре направления у корня, затем три на родителя. Каноническая ссылка
   хранится отдельно от номера слота, чтобы не менять порядок и историю луча. */
__kernel void k_expand(__global ushort *S, __global const char *LR, __global const char *LC,
                       __global const ulong *RK, __global const ulong *CK, __global const long *SI,
                       __global const ulong *SC, __global ulong *tables, __global ulong *memo,
                       __global const long *info, __global const char *valid, __global const long *geo,
                       __global const ulong *zob_blank, __global const long *prm, __global const double *fprm,
                       __global long *CI, __global ulong *CU, __global char *CB, int n, int width,
                       EXTRA_BUFFERS, int rows_per_chunk, EXTRA_TABLES, int part_bits) {
    int t = get_global_id(0);
    if (t >= n) return;
    CAND(CI, C_R, t) = LONG_MAX;
    CAND(CI, C_G, t) = LONG_MAX;
    CU[t] = 0;
    CB[t] = 0;
    int root = info[LEVEL] == 0;
    int p = root ? 0 : t / 3;
    if (info[DONE] || p >= info[SIZE]) return;
    int d = root ? t : t % 3;
    if (!root && d >= STATE(SI, S_REVERSE, p)) ++d;
    int z = STATE(SI, S_Z, p);
    if (!valid[z * 4 + d]) return;
    int j = z + prm[P_OFFS + d];
    int cells = prm[P_N], rows = prm[P_ROWS], cols = prm[P_COLS], blank = prm[P_BLANK];
    int rp = STATE(SI, S_ROW, p);
    __global const ushort *board = board_row(rp, (cells + 3) & ~3, rows_per_chunk, STATE_BUFFERS);
    int k = board[j];
    CAND(CI, C_LINK, t) = (p << 2) | d;
    CAND(CI, C_J, t) = j;
    CAND(CI, C_K, t) = k;
    ulong zj = zob(j, k, cells), zz = zob(z, k, cells);
    ulong nc = SC[p] ^ zj ^ zz ^ zob_blank[z] ^ zob_blank[j];
    CU[t] = nc;
    long g = STATE(SI, S_G, p) + prm[P_STEP + d];
    CAND(CI, C_G, t) = g;
    long dj = tile_distance(k, j, geo, cells, prm, fprm);
    long dz = tile_distance(k, z, geo, cells, prm, fprm);
    long h = STATE(SI, S_H, p) - dj + dz;
    int hr = GEO(HOME_R, k), hc = GEO(HOME_C, k);
    int zr = GEO(CELL_R, z), zc = GEO(CELL_C, z);
    int jr = GEO(CELL_R, j), jc = GEO(CELL_C, j);
    int line = -1, conf = -1;
    ulong code = 0;
    if (d < 2 && (hr == zr || hr == jr)) {
        line = hr;
        code = AT(RK, rows, rp, hr) ^ (hr == zr ? zz : zj);
    } else if (d >= 2 && (hc == zc || hc == jc)) {
        line = hc;
        code = AT(CK, cols, rp, hc) ^ (hc == zc ? zz : zj);
    }
    if (line >= 0) {
        ulong key = mix_hash(code);
        conf = 0;
        if (key) {
            __global ulong *entry = memo + (key >> prm[P_MEMO_SHIFT]);
            /* Хеш линии и число конфликтов публикуются одним словом: несколько
               кандидатов могут одновременно пополнять один слот кэша. */
            ulong old = atom_add(entry, 0UL);
            if (old && ((old ^ key) >> 8) == 0)
                conf = old & 255;
            else {
                conf = d < 2
                    ? conflicts(board + line * cols, 1, cols, line, zc, line == zr ? k : blank,
                                geo, cells, HOME_R, HOME_C, blank)
                    : conflicts(board + line, cols, rows, line, zr, line == zc ? k : blank,
                                geo, cells, HOME_C, HOME_R, blank);
                atom_xchg(entry, (key & ~255UL) | (ulong)conf);
            }
        }
        h += d < 2 ? (prm[P_CU] + prm[P_CD]) * (conf - AT(LR, rows, rp, line))
                   : (prm[P_CL] + prm[P_CR]) * (conf - AT(LC, cols, rp, line));
    }
    CAND(CI, C_H, t) = h;
    CAND(CI, C_CF, t) = conf;
    long rank = prm[P_EVEN] ? h + g : h;
    if (prm[P_PULL]) {
        long sx = STATE(SI, S_SX, p) + (dz > 0) * zc - (dj > 0) * jc;
        long sy = STATE(SI, S_SY, p) + (dz > 0) * zr - (dj > 0) * jr;
        long m = STATE(SI, S_M, p) + (dz > 0) - (dj > 0);
        double off = (double)(abs(jc * m - sx) + abs(jr * m - sy)) / (double)max(m, 1L);
        rank += convert_long_rte(fprm[2] * off);
        CAND(CI, C_SX, t) = sx;
        CAND(CI, C_SY, t) = sy;
        CAND(CI, C_M, t) = m;
    }
    CAND(CI, C_R, t) = rank;
    ulong key = mix_hash(nc);
    CAND(CU, 1, t) = key;
    uint shift = prm[P_SHIFT];
    size_t slots = (size_t)1 << (64 - shift);
    CB[t] = (seen(info[CUR] * slots, key, shift, part_bits, TABLE_BUFFERS)
             || seen((1 - info[CUR]) * slots, key, shift, part_bits, TABLE_BUFFERS)) ? 2 : 1;
}

/* В группе равных хешей отмечает первого кандидата в порядке order. */
__kernel void k_group_first(__global const long *order, __global const ulong *CU,
                            __global char *CB, int n, int width) {
    int i = get_global_id(0);
    if (i < n) CAND(CB, 1, order[i]) = i == 0 || CU[order[i]] != CU[order[i-1]];
}

/* По порядку отбора записывает флаг годности кандидата и зону пустой клетки. */
__kernel void k_ok(__global const long *order, __global long *CI, __global const char *CB,
                   __global const long *geo, int n, int width, int cells) {
    int i = get_global_id(0);
    if (i >= n) return;
    int c = order[i];
    int ok = CB[c] == 1 && CAND(CB, 1, c);
    CAND(CI, C_OK, i) = ok;
    CAND(CI, C_ZK, i) = ok ? GEO(ZONE, CAND(CI, C_J, c)) : LONG_MAX;
}

/* Гистограмма годных мест зоны в последовательном отрезке общего порядка. */
__kernel void k_zone_hist(__global const long *CI, __global int *hist, int bins, int n, int width) {
    __local int counts[ZONE_BINS];
    int lane = get_local_id(0), step = get_local_size(0), segment = get_group_id(0);
    for (int z = lane; z < bins; z += step) counts[z] = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    int start = segment * ZONE_SEGMENT;
    for (int i = start + lane; i < min(start + ZONE_SEGMENT, n); i += step) {
        long z = CAND(CI, C_ZK, i);
        if (z != LONG_MAX) atomic_inc(&counts[z]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int z = lane; z < bins; z += step) hist[(size_t)segment * bins + z] = counts[z];
}

/* Для каждой зоны вычисляет остаток квоты при входе в очередной отрезок. */
__kernel void k_zone_allow(__global int *hist, int bins, int segments, int cap) {
    int z = get_global_id(0);
    if (z >= bins) return;
    int left = cap;
    for (int s = 0; s < segments; ++s) {
        size_t at = (size_t)s * bins + z;
        int count = hist[at];
        hist[at] = count <= left ? -1 : left;
        left = max(0, left - count);
    }
}

/* Только в граничном для зоны отрезке важен порядок отдельных мест. Места идут частями по размеру группы:
   сколько мест зоны было в прошлых частях - в counts, внутри части - перебором (как в gpubeam; прежде каждое
   место перебирало все прошлые места отрезка). */
__kernel void k_zone_filter(__global long *CI, __global const int *hist, int bins, int n, int width) {
    __local int zones[ZONE_SEGMENT], counts[ZONE_BINS];
    int lane = get_local_id(0), step = get_local_size(0), segment = get_group_id(0);
    int start = segment * ZONE_SEGMENT, length = min(ZONE_SEGMENT, n - start);
    for (int p = lane; p < length; p += step) {
        long z = CAND(CI, C_ZK, start + p);
        zones[p] = z == LONG_MAX ? -1 : (int)z;
    }
    for (int z = lane; z < bins; z += step) counts[z] = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int first = 0; first < length; first += step) {
        int p = first + lane, z = p < length ? zones[p] : -1;
        int left = z >= 0 ? hist[(size_t)segment * bins + z] : -1;
        int mine = 0;   /* у последнего места зоны в части - сколько их в части */
        if (left > 0) {
            int before = counts[z];
            mine = 1;
            for (int j = first; j < min(first + step, length); ++j) {
                if (zones[j] != z) continue;
                if (j < p) {
                    ++before;
                    ++mine;
                } else if (j > p) {
                    mine = 0;
                    break;
                }
            }
            if (before >= left) CAND(CI, C_OK, start + p) = 0;
        } else if (left == 0) {
            CAND(CI, C_OK, start + p) = 0;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (mine) counts[z] += mine;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

/* Запоминает в zstart позиции первых кандидатов каждой зоны в перестановке. */
__kernel void k_zone_start(__global const long *order, __global const long *CI,
                           __global long *zstart, int n, int width) {
    int j = get_global_id(0);
    if (j >= n) return;
    long z = CAND(CI, C_ZK, order[j]);
    if (z != LONG_MAX && (j == 0 || CAND(CI, C_ZK, order[j-1]) != z)) zstart[z] = j;
}

/* Оставляет первые cap годных кандидатов каждой зоны. */
__kernel void k_zone_cap(__global const long *order, __global long *CI,
                         __global const long *zstart, int cap, int n, int width) {
    int j = get_global_id(0);
    if (j >= n) return;
    int i = order[j];
    long z = CAND(CI, C_ZK, i);
    if (z != LONG_MAX && j - zstart[z] >= cap) CAND(CI, C_OK, i) = 0;
}

/* По префиксной сумме годных формирует список потомков и размер нового уровня. */
__kernel void k_select(__global const long *order, __global const long *CI,
                       __global long *WI, __global long *info, int n, int width) {
    int i = get_global_id(0);
    if (i < width) {
        STATE(WI, W_FIRST, i) = LONG_MAX;
        STATE(WI, W_USED, i) = 0;
    }
    if (i >= n) return;
    long cum = CAND(CI, C_CUM, i);
    if (CAND(CI, C_OK, i) && cum <= info[LIMIT]) {
        STATE(WI, W_SEL, cum - 1) = order[i];
        STATE(WI, W_LINK, cum - 1) = CAND(CI, C_LINK, order[i]);
    }
    if (i == n - 1) {
        info[TAKEN] = min(cum, info[LIMIT]);
        if (!info[TAKEN]) info[DONE] = 1;
    }
}

/* Отдельная группа получает ту же квоту, её места рассматриваются в общем порядке уровня. */
__kernel void k_divert(__global const long *order, __global const long *CI, __global const char *CB,
                       __global long *WI, __global long *info, int cap, int group_size, int n, int width) {
    if (get_global_id(0) || info[DONE]) return;
    int taken = 0;
    for (int pos = 0; pos < n; ++pos) {
        int i = order[pos];
        if (CB[i] != 1 || !CAND(CB, 1, i) ||
            (CAND(CI, C_OK, pos) && CAND(CI, C_CUM, pos) <= info[LIMIT])) continue;
        int count = 0;
        if (cap) {
            for (int s = 0; s < taken; ++s)
                count += CAND(CI, C_ZK, STATE(WI, W_LINK, s)) == CAND(CI, C_ZK, pos);
            if (count >= cap) continue;
        }
        STATE(WI, W_SEL, taken) = i;
        STATE(WI, W_LINK, taken++) = pos;
        if (taken == min(group_size, (int)info[LIMIT])) break;
    }
    for (int s = 0; s < taken; ++s) STATE(WI, W_LINK, s) = CAND(CI, C_LINK, STATE(WI, W_SEL, s));
    info[TAKEN] = taken;
    if (taken) info[BEST_H] = LONG_MAX;
    else info[DONE] = 1;
}

/* Регистрирует выбранных потомков в таблице и первого потомка каждого родителя. */
__kernel void k_settle(__global long *WI, __global const ulong *CU, __global ulong *tables,
                       __global const long *info, int shift, int width, EXTRA_TABLES, int part_bits) {
    int s = get_global_id(0);
    if (s >= info[TAKEN]) return;
    int selected = STATE(WI, W_SEL, s);
    atom_min(&STATE(WI, W_FIRST, STATE(WI, W_LINK, s) >> 2), (long)s);
    ulong key = CAND(CU, 1, selected);
    if (!key) return;
    size_t slots = (size_t)1 << (64 - shift), first = info[CUR] * slots;
    for (size_t i = key >> shift; ; i = (i + 1) & (slots - 1)) {
        ulong old = atom_cmpxchg(table_slot(first + i, part_bits, TABLE_BUFFERS), 0UL, key);
        if (old == 0 || old == key) return;
    }
}

/* Помечает строки родителей, остающиеся у первого потомка, и запросы копий. */
__kernel void k_used(__global long *WI, __global const long *SI, __global const long *info,
                     int width) {
    int s = get_global_id(0);
    if (s >= width) return;
    STATE(WI, W_COPY, s) = 0;
    if (s < info[TAKEN]) {
        int p = STATE(WI, W_LINK, s) >> 2;
        if (STATE(WI, W_FIRST, p) == s) STATE(WI, W_USED, STATE(SI, S_ROW, p)) = 1;
        else STATE(WI, W_COPY, s) = 1;
    }
}

/* Раздача строк потомкам, как в gpubeam: в каждой группе - включающие суммы W_USED и W_COPY (в строках C_OK
   и C_CUM: после отбора они свободны до следующего хода), суммы групп - в used_totals и copy_totals.
   Прежний k_rows шёл одной группой и занимал до четверти хода. */
__kernel void k_rows_scan(__global const long *WI, __global long *CI, __global int *used_totals,
                          __global int *copy_totals, int width) {
    __local int used[GROUP_CAP], copies[GROUP_CAP];
    int lane = get_local_id(0), r = get_global_id(0), group_size = get_local_size(0);
    used[lane] = r < width ? (int)STATE(WI, W_USED, r) : 0;
    copies[lane] = r < width ? (int)STATE(WI, W_COPY, r) : 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int gap = 1; gap < group_size; gap *= 2) {
        int u = lane >= gap ? used[lane-gap] : 0, c = lane >= gap ? copies[lane-gap] : 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        used[lane] += u;
        copies[lane] += c;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (r < width) {
        CAND(CI, C_OK, r) = used[lane];
        CAND(CI, C_CUM, r) = copies[lane];
    }
    if (lane == group_size - 1) {
        used_totals[get_group_id(0)] = used[lane];
        copy_totals[get_group_id(0)] = copies[lane];
    }
}

/* Строки, не занятые первыми потомками, - по порядку в W_FREE (used_totals - начала групп после scan_totals). */
__kernel void k_free(__global long *WI, __global const long *CI, __global const int *used_totals, int width) {
    int r = get_global_id(0);
    if (r < width && !STATE(WI, W_USED, r))
        STATE(WI, W_FREE, r - (CAND(CI, C_OK, r) + used_totals[get_group_id(0)])) = r;
}

/* Потомкам с копией строки - свободные строки по порядку (W_NEW_ROW; эти потомки подряд - в W_CL, их число -
   info[NCOPY]), остальным - строка родителя (copy_totals - начала групп после scan_totals). */
__kernel void k_assign(__global long *WI, __global const long *SI, __global const long *CI,
                       __global const int *copy_totals, __global long *info, int width) {
    int s = get_global_id(0);
    if (s == width - 1) info[NCOPY] = CAND(CI, C_CUM, s) + copy_totals[get_group_id(0)];
    if (s >= info[TAKEN]) return;
    if (STATE(WI, W_COPY, s)) {
        int c = (int)(CAND(CI, C_CUM, s) + copy_totals[get_group_id(0)]) - 1;
        STATE(WI, W_NEW_ROW, s) = STATE(WI, W_FREE, c);
        STATE(WI, W_CL, c) = s;
    } else {
        STATE(WI, W_NEW_ROW, s) = STATE(SI, S_ROW, STATE(WI, W_LINK, s) >> 2);
    }
}

/* Первая ось копирует слова поля и данные линий, вторая перебирает запросы копий. */
__kernel void k_copy(__global const long *WI, __global const long *SI, __global ushort *S,
                     __global char *LR, __global char *LC, __global ulong *RK, __global ulong *CK,
                     __global const long *info, int width, int rows, int cols, EXTRA_BUFFERS,
                     int rows_per_chunk) {
    int x = get_global_id(0), nw = (rows * cols + 3) / 4;
    if (x >= nw + rows + cols) return;
    for (int k = get_global_id(1); k < info[NCOPY]; k += get_global_size(1)) {
        int s = STATE(WI, W_CL, k), dst = STATE(WI, W_NEW_ROW, s);
        int src = STATE(SI, S_ROW, STATE(WI, W_LINK, s) >> 2);
        if (x < nw) {
            __global const ulong *from = (__global const ulong *)board_row(src, nw*4, rows_per_chunk, STATE_BUFFERS);
            __global ulong *to = (__global ulong *)board_row(dst, nw*4, rows_per_chunk, STATE_BUFFERS);
            to[x] = from[x];
        } else if (x < nw + rows) {
            AT(LR, rows, dst, x - nw) = AT(LR, rows, src, x - nw);
            AT(RK, rows, dst, x - nw) = AT(RK, rows, src, x - nw);
        } else {
            int c = x - nw - rows;
            AT(LC, cols, dst, c) = AT(LC, cols, src, c);
            AT(CK, cols, dst, c) = AT(CK, cols, src, c);
        }
    }
}

/* Ссылка для восстановления префикса: биты 30–31 помечают изменение оценки,
   биты 28–29 — допустимый последний ход из соседнего с целью состояния. */
inline uint prefix_link(uint link, int tile, int j, int z, int cells, int cols,
                        int mode, ulong hash, __global const ulong *goals, int has_goal) {
    uint tag;
    if (mode == 2) {
        int before = abs(tile / cols - j / cols) + abs(tile % cols - j % cols);
        int after = abs(tile / cols - z / cols) + abs(tile % cols - z % cols);
        tag = after > before;
    } else {
        tag = (tile == z) + 2 * (tile == j);
    }
    link |= tag << 30;
    int last = cells - 1;
    if (has_goal && z != last) {
        uint above = j == last - cols && hash == goals[0];
        uint left = cols > 1 && j == last - 1 && hash == goals[1];
        link |= (above + 2 * left) << 28;
    }
    return link;
}

/* Применяет ход в собственной строке потомка, обновляет хеши линий и ссылку на родителя. */
__kernel void k_apply(__global const long *WI, __global ushort *S, __global char *LR, __global char *LC,
                      __global ulong *RK, __global ulong *CK, __global const long *CI,
                      __global const ulong *CU, __global const long *geo, __global const long *prm,
                      __global long *SI2, __global ulong *SC2, __global uint *par, int slot,
                      __global const long *info, __global const ulong *goals, int width, int has_goal,
                      EXTRA_BUFFERS, int rows_per_chunk) {
    int s = get_global_id(0);
    if (s >= info[TAKEN]) return;
    int i = STATE(WI, W_SEL, s), rw = STATE(WI, W_NEW_ROW, s);
    uint link = (uint)STATE(WI, W_LINK, s);
    int d = link & 3, k = CAND(CI, C_K, i), j = CAND(CI, C_J, i);
    int z = j - prm[P_OFFS + d];
    int cells = prm[P_N], rows = prm[P_ROWS], cols = prm[P_COLS];
    __global ushort *board = board_row(rw, (cells + 3) & ~3, rows_per_chunk, STATE_BUFFERS);
    board[z] = k;
    board[j] = prm[P_BLANK];
    int r = GEO(HOME_R, k), c = GEO(HOME_C, k), cf = CAND(CI, C_CF, i);
    if (cf >= 0) {
        if (d < 2) AT(LR, rows, rw, r) = cf;
        else AT(LC, cols, rw, c) = cf;
    }
    ulong zj = zob(j, k, cells), zz = zob(z, k, cells);
    if (GEO(CELL_R, j) == r) AT(RK, rows, rw, r) ^= zj;
    if (GEO(CELL_R, z) == r) AT(RK, rows, rw, r) ^= zz;
    if (GEO(CELL_C, j) == c) AT(CK, cols, rw, c) ^= zj;
    if (GEO(CELL_C, z) == c) AT(CK, cols, rw, c) ^= zz;
    STATE(SI2, S_Z, s) = j;
    STATE(SI2, S_REVERSE, s) = d ^ 1;
    STATE(SI2, S_H, s) = CAND(CI, C_H, i);
    STATE(SI2, S_G, s) = CAND(CI, C_G, i);
    STATE(SI2, S_ROW, s) = rw;
    ulong hash = CU[i];
    SC2[s] = hash;
    if (prm[P_PULL]) {
        STATE(SI2, S_SX, s) = CAND(CI, C_SX, i);
        STATE(SI2, S_SY, s) = CAND(CI, C_SY, i);
        STATE(SI2, S_M, s) = CAND(CI, C_M, i);
    }
    AT(par, width, slot, s) = prm[P_PREFIX]
        ? prefix_link(link, k, j, z, cells, cols, prm[P_PREFIX], hash, goals, has_goal)
        : link;
}

/* Завершает уровень слота slot. Для pull находит минимум по тройке
   (оценка, цена, индекс), независимо от размера рабочей группы. */
__kernel void k_best(__global const long *SI, __global long *info, __global long *plen,
                     int slot, int pull, int width) {
    __local long bh[GROUP_CAP], bg[GROUP_CAP];
    __local int bi[GROUP_CAP];
    if (info[DONE]) return;
    int tid = get_local_id(0), threads = get_local_size(0), taken = info[TAKEN], b = 0;
    if (pull) {
        long h = LONG_MAX, g = LONG_MAX;
        b = INT_MAX;
        for (int s = tid; s < taken; s += threads) {
            long hs = STATE(SI, S_H, s), gs = STATE(SI, S_G, s);
            if (hs < h || (hs == h && gs < g)) {
                h = hs; g = gs; b = s;
            }
        }
        bh[tid] = h; bg[tid] = g; bi[tid] = b;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int step = threads / 2; step; step /= 2) {
            if (tid < step) {
                int o = tid + step;
                if (bh[o] < bh[tid] || (bh[o] == bh[tid] &&
                    (bg[o] < bg[tid] || (bg[o] == bg[tid] && bi[o] < bi[tid])))) {
                    bh[tid] = bh[o]; bg[tid] = bg[o]; bi[tid] = bi[o];
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (tid == 0) b = bi[0];
    }
    if (tid == 0) {
        long h = STATE(SI, S_H, b), g = STATE(SI, S_G, b);
        info[SIZE] = taken;
        ++info[LEVEL];
        ++info[STEPS];
        plen[slot] = taken;
        if (h < info[BEST_H] || (h == info[BEST_H] && g < info[BEST_G])) {
            info[BEST_H] = h;
            info[BEST_G] = g;
            info[BEST_LEVEL] = info[LEVEL];
            info[BEST_I] = b;
        }
    }
}
