"""Решатель.
1. Поле сводится к меньшему: по очереди собирается верхний ряд или левый столбец оставшейся области,
   пока она не станет не больше 2 x 3 (или 3 x 2). Линия заполняется с того из двух концов несобранной части,
   где фишку поставить дешевле; две последние соседние клетки - поворотом.
   Путь фишки ищется A* по состояниям (клетка фишки, сторона свободной клетки) с учётом цен ходов:
   так находятся «лесенки» (шаг с поворотом дешевле шага по прямой) и выгодная сторона подхода.
   Из путей свободной клетки выбираются те, что попутно сдвигают другие фишки к их местам: сдвиг фишки
   обходится добавкой по тому, насколько он удлиняет её будущий путь (шаг от места вдоль главной оси,
   по которой фишка пойдёт по прямой, - дороже всего, шаг вбок почти ничего не меняет, фишка
   чаще идёт «лесенкой»). Сборка короче примерно на 30%.
2. Последний блок (не больше 6 клеток) решается полным перебором (Дейкстра): выбирается расположение
   с максимумом 100 * P - стоимость. Для нерешаемого поля так получается P = N*M - 2.
3. Готовые ходы переоптимизируются (polish): каждый участок пути свободной клетки, лежащий в прямоугольнике
   до 3 x 3 (или 2 x 4), заменяется самым дешёвым путём между теми же расположениями фишек. Так убираются
   лишние обходы, на которые идёт сборка ради попутных сдвигов, - около 2,5% ходов. Готовый ответ ещё раз
   переоптимизируется в прямоугольниках до 4 x 4 (deep_polish), на малых полях многократно и двумя
   поисками (с оценкой по конфликтам в линиях и без неё), из двух результатов берётся лучший.
   На полях до 400 клеток сборка делается в 12 вариантах (веса добавки за сдвиг, порядок ряд/столбец),
   берётся лучший. Поля до 9 клеток решаются перебором всех расположений.
4. Из всей последовательности перемещений берётся префикс с наибольшей целевой функцией F.
   Если уже по первым линиям видно, что сборка не окупится (большие случайные поля), она бросается.
   На полях больше 100 x 100 сборка не начинается, если не окупается даже по нижней оценке (сумма
   расстояний фишек до мест с ценами ходов).
5. Отдельно пробуется жадная установка только выгодных фишек (каждая дешевле 100), с нуля и после
   лучшего префикса полной сборки. На больших случайных полях выигрывает этот вариант.
6. Поле до 25 x 25 и почти собранное поле любого размера (фишки смещены в среднем не больше чем на 2 клетки,
   как у поля, перемешанного ходами от собранного) ещё и распутывается (unwind): свободная клетка ведётся так,
   чтобы фишки шли к своим местам (у перемешанного поля - назад по следу перемешивания), остаток решается
   как обычно.
7. Поле до 225 клеток (15 x 15) ещё и решается лучевым поиском (beam): ход за ходом остаются тысячи лучших расположений
   по оценке «расстояния фишек до мест + конфликты в линиях», так что ходы выбираются по всему полю сразу
   (на 6 x 6 - 10 x 10 до 20% меньше ходов, чем у сборки по линиям); остаток тоже решается как обычно.
   Решаемое поле от 36 клеток ищется ещё и втрое более широким лучом, от 25 клеток - очень широким
   (15 млн расположений, на 10 x 10 вдесятеро больше обычного). Поиски «сначала дальние фишки» (к оценке
   добавляется квадрат расстояния фишки и удаление свободной клетки от беспорядка) идут обычным лучом,
   а от 36 клеток - ещё и очень широким.
   Нерешаемое поле поиск ведёт ещё и к расположениям с P = N*M - 2: в правом нижнем углу фишка одной
   из клеток на чётном расстоянии от угла, свободная клетка - на её месте. До такого расположения поиск
   может дойти до конца, а сборка оставляет лишнюю фишку только в последнем блоке. На полях до 16 клеток
   пробуются все такие клетки (на 4 x 4 - точный оптимум на 22 полях из 24), на больших - три, а от 25 клеток
   к лучшей из них ищет ещё и очень широкий луч.
   В ответ идёт вариант с наибольшей F.
8. Поля от 10 до 16 клеток (4 x 4, 3 x 5, 3 x 4, 2 x 5 - 2 x 7) решаются точно (exact_search): A* по расположениям
   с оценкой по аддитивным базам шаблонов (группы до 5 фишек, максимум по двум разбиениям фишек на группы),
   к собранному полю, у нерешаемого - к лучшему из расположений с P = N*M - 2. Границу поиску даёт быстрое
   решение (сборка, жадные установки, лучевой поиск). Если поиск закончен и по расстояниям фишек видно, что
   ставить меньше фишек невыгодно, найденное - оптимум (на 40 полях 4 x 4 совпало с отдельным точным
   решателем на C), и остальные поиски не нужны: 4 x 4 решается за 5-10 с.
9. Поле от 225 клеток, которое окупается собрать целиком, решается ещё и по частям: края - сборкой по линиям,
   середина до 15 x 15 - как отдельное поле (solve_middle); и по очереди: лучевые поиски по не собранной
   области до 25 x 25, где они застряли - одна линия сборкой, и снова поиски (solve_rounds, с обычным лучом
   и лучом в 3 и 6 раз шире, а с широким - ещё и с области до 30 x 30 и 35 x 35; где поиски застряли,
   в вариантах с возвратом свободная клетка сначала возвращается в угол области или к середине беспорядка
   и поиски идут снова, пока это дешевле линии). У каждого варианта поисков по очереди есть ещё два решения:
   на поздней стадии беспорядок у края области решается отдельным полем - окном до 5 или до 15 линий
   (_edge_window); большие окна решаются и сами поисками по очереди.
   Все эти способы решения друг от друга не зависят, и main.py решает их одновременно в отдельных процессах
   (workers).
"""
import bisect
import heapq
import multiprocessing
import os
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from itertools import combinations
import numpy as np
import defines as ud
import checker as ch

EMPTY = ud.EMPTY_CELL_VALUE

# виды шага соседней клетки: вниз, вверх, вправо, влево (смещение того, кто двигается)
STEP_DOWN, STEP_UP, STEP_RIGHT, STEP_LEFT = range(4)
# фишка едет навстречу свободной клетке: свободная вниз -> фишка вверх и т.д.
TILE_DIR_FOR_BLANK_STEP = (ud.UP_IVAL, ud.DOWN_IVAL, ud.LEFT_IVAL, ud.RIGHT_IVAL)
OPPOSITE_DIR = {ud.UP_IVAL: ud.DOWN_IVAL, ud.DOWN_IVAL: ud.UP_IVAL, ud.LEFT_IVAL: ud.RIGHT_IVAL, ud.RIGHT_IVAL: ud.LEFT_IVAL}
# добавка за сдвиг фишки от её места вдоль главной оси при сборке, в шагах «лесенкой»:
# для фишек текущей линии и остальных (см. Board._away_penalty). С переоптимизацией (polish) часть лишних
# обходов потом убирается, поэтому добавки больше, чем без неё (было 6 и 3)
AWAY_LINE = 8
AWAY_OTHER = 4
# прогноз стоимости оставшейся сборки умножается на это число: первые линии дороже остальных
# (попутные сдвиги фишек к местам постепенно упорядочивают поле), так что прогноз по ним завышен
GIVE_UP_OPTIMISM = 0.6
FINAL_BLOCK_MAX_CELLS = 6   # последний блок, который решается перебором (2 x 3, 3 x 2, 2 x 2)
# переоптимизация готовых ходов (polish): формы прямоугольников (строк, столбцов), в которых участок пути
# свободной клетки заменяется самым дешёвым, и предел числа состояний в одном поиске
POLISH_SHAPES = ((3, 3), (2, 4), (4, 2))
POLISH_NODE_LIMIT = 300
# дополнительная переоптимизация результата (deep_polish): формы прямоугольников; решения длиннее
# LIGHT ходов получают один лёгкий проход, не длиннее HEAVY - ещё и проходы участками до 40 ходов
# с оценкой по конфликтам в линиях (_box_path_lc) и отдельно без неё, берётся лучшее
DEEP_POLISH_SHAPES = ((4, 4), (3, 5), (5, 3))     # не больше 16 клеток: _box_path отводит клетке 4 бита
DEEP_POLISH_LIGHT_MOVES = 4000
DEEP_POLISH_HEAVY_MOVES = 400
# результаты поисков в окне при глубокой переоптимизации (кроме самой лёгкой): одни и те же участки ищутся
# снова при повторных проходах и у разных вариантов решения одного поля (у них общие куски). Ключ - вид
# поиска, размеры окна, цены, расположение в окне (фишки - номера их клеток в конечном расположении окна),
# предел стоимости и числа состояний, так что ответ тот же, что у нового поиска. Сбрасываются в начале
# каждого решения и когда их больше WINDOW_CACHE_MAX
WINDOW_CACHE_MAX = 200_000
_window_results = {}
_NOT_SEARCHED = object()
EXACT_MAX_CELLS = 9     # поля не больше стольких клеток (3 x 3, 2 x 4) решаются полным перебором расположений
# поля до EXACT_SEARCH_MAX_CELLS клеток (4 x 4, 3 x 5, 3 x 4, 2 x 7...) - точный поиск A* (exact_search):
# у клетки 4 бита, расположение - одно 64-битное число. У полей шириной 2 поиск долгий (2 x 8 - больше
# 10 млн расположений), они - не больше EXACT_SEARCH_NARROW_CELLS клеток. EXACT_SEARCH_STATES - предел
# числа расположений в таблице поиска (с очередью - около 0,5 Гбайт); на 4 x 4 нужно до 4 млн
EXACT_SEARCH_MAX_CELLS = 16
EXACT_SEARCH_NARROW_CELLS = 14
EXACT_SEARCH_STATES = 10_000_000
PATTERN_TILES = 5       # фишек в шаблоне оценки точного поиска: база шаблона - 16^5 * число областей
# разбиения фишек 4 x 4 на шаблоны: классическое 5-5-5 и транспонированное
PATTERNS_4X4 = (((1, 2, 3, 5, 6), (4, 7, 8, 11, 12), (9, 10, 13, 14, 15)),
                ((1, 5, 9, 2, 6), (13, 10, 14, 11, 15), (3, 7, 4, 8, 12)))
# варианты сборки: веса добавки за сдвиг (прочих фишек, фишек линии) и порядок у квадратной области
# (True - сначала столбец). На полях до PORTFOLIO_MAX_CELLS клеток собираются все варианты и берётся лучший
# (5 x 5 - 8 x 8: на 5-6% меньше ходов, 10 x 10 - 20 x 20: F на 1% больше); на больших полях выигрыш
# меньше 1% при многократном времени, там только первый вариант. Если решение не длиннее
# DEEP_POLISH_HEAVY_MOVES ходов, deep_polish доводит PORTFOLIO_DEEP лучших вариантов и первый
CONSTRUCT_VARIANTS = tuple((away, col_first)
                           for away in ((AWAY_OTHER, AWAY_LINE), (3, 6), (5, 10), (4, 12), (6, 8), (3, 10))
                           for col_first in (False, True))
PORTFOLIO_MAX_CELLS = 400
PORTFOLIO_DEEP = 2
# на полях больше стольких клеток (по условию поле не больше 100 x 100) полная сборка не делается, если даже
# по нижней оценке она не окупится: там первая же её линия, после которой это видно (construct, give_up),
# собирается от минуты (200 x 200) до часов (1000 x 1000). На меньших полях сборка всё равно делается:
# её начало бывает выгодным, даже когда вся сборка не окупается (дорогие ходы)
SKIP_HOPELESS_MIN_CELLS = 100 * 100
# вывод хода решения (main.py включает его на больших полях, где решение идёт долго): None - решатель
# ничего не сообщает, иначе функция progress(text, stage), которую решатель вызывает в начале каждого этапа
# (stage=True, text - название этапа) и по ходу этапа (stage=False, text - сколько сделано)
progress = None
GREEDY_BLOCK = 8    # сторона квадратов, по которым жадная установка ищет ближайшие выгодные фишки
# распутывание почти собранного поля (unwind): оно пробуется, если фишки смещены от мест в среднем не больше
# чем на UNWIND_MAX_SHIFT клеток (у поля, перемешанного случайными ходами от собранного, - 1-2 клетки,
# у случайного поля 10 x 10 - около 6,6) и не больше доли UNWIND_REL_SHIFT от среднего смещения
# у случайного поля того же размера (у малых полей оно само около 2 клеток). Поиск - не больше UNWIND_NODES
# состояний (если он ничего не нашёл - ещё раз с вчетверо большим пределом), выполняется доля UNWIND_COMMIT
# пути к лучшему узлу; штраф за пару фишек своей линии в обратном порядке - UNWIND_CONFLICT выходов из линии
# и возвратов в неё
UNWIND_MAX_SHIFT = 2.0
UNWIND_REL_SHIFT = 0.6
# на полях до UNWIND_ALWAYS_CELLS клеток распутывание пробуется всегда: и на случайных полях оно даёт F выше
# (4 x 4 - 25 x 25), а на полях больше застревает в начале и только тратит время
UNWIND_ALWAYS_CELLS = 25 * 25
UNWIND_NODES = 2000
UNWIND_COMMIT = 0.25
UNWIND_CONFLICT = 6
# лучевой поиск по всему полю (beam) на полях до BEAM_MAX_CELLS клеток: на каждом ходу остаются ширина луча
# лучших расположений; всего их BEAM_STATES_PER_CELL на клетку поля (10 x 10 - 1,5 млн, около 2 с), ширина -
# это число / оценка числа ходов (удвоенная сумма расстояний фишек до мест), но не больше BEAM_MAX_WIDTH.
# Поиск кончается, если лучшая оценка BEAM_STALL ходов подряд не улучшалась. На полях больше 10 x 10 поиск
# обычно застревает раньше конца, но и так на 28 полях 11 x 11 - 15 x 15, 10 x 20, 8 x 25 решения лучше на 17
# (в среднем +113 F), время решения таких полей - около 40 с вместо 12 с
BEAM_MAX_CELLS = 15 * 15
BEAM_STATES_PER_CELL = 15000
BEAM_MAX_WIDTH = 20000
BEAM_STALL = 40
# таблица уже бывших расположений заводится на ширину луча * оценку числа ходов, но не больше чем на
# BEAM_SEEN_LEVELS ходов (если поиск идёт дольше, она растёт сама): поиски по очереди на больших областях
# застревают через сотни ходов, а таблица на удвоенную сумму расстояний (область 35 x 35 - 30 тыс. ходов)
# занимала до 8 ГБ, и первая запись в каждую её страницу памяти стоила больше самого поиска
BEAM_SEEN_LEVELS = 5000
# нерешаемое поле: лучевой поиск ещё и ведётся к расположениям с P = N*M - 2 (фишка одной из клеток в правом
# нижнем углу, свободная клетка на её месте). На полях до BEAM_ALL_DEFECTS_CELLS клеток пробуются все такие
# клетки (на 4 x 4 так получился точный оптимум на 22 случайных полях из 24, на двух - на 1 и 5 меньше),
# на больших - BEAM_DEFECTS клеток, для фишек которых путь в угол дешевле всего по сравнению с путём на своё место
BEAM_ALL_DEFECTS_CELLS = 16
BEAM_DEFECTS = 3
BEAM_DEFECTS_DEEP = 2   # из них глубокая переоптимизация доводит столько лучших
# на решаемом поле от BEAM_WIDE_MIN_CELLS клеток - ещё один поиск с в BEAM_WIDE раз большим числом состояний:
# шире луч - в среднем лучше решение (на 23 решаемых полях 6 x 6 - 10 x 10 в среднем +39 F), хотя на отдельных
# полях узкий поиск лучше, поэтому пробуются оба. На полях 4 x 4 и 5 x 5 выигрыша почти нет, на нерешаемых
# полях разные решения и так дают поиски к расположениям с фишкой в углу
BEAM_WIDE = 3
BEAM_WIDE_MIN_CELLS = 36
# на поле от BEAM_HUGE_MIN_CELLS клеток - ещё поиск с BEAM_HUGE_STATES расположений (на 10 x 10 вдесятеро больше
# обычного, на 6 x 6 - в 28 раз, 13-19 с), ширина луча до BEAM_HUGE_MAX_WIDTH; на нерешаемом поле - к лучшей
# из клеток defect_cells. На 34 полях 6 x 6 - 10 x 10 лучше на 27, хуже ни на одном: решаемые в среднем +26 F,
# нерешаемые +160 F; на 5 x 5 - +6 F
BEAM_HUGE_STATES = 15_000_000
BEAM_HUGE_MAX_WIDTH = 100_000
BEAM_HUGE_MIN_CELLS = 25
# на поле от BEAM_FAR_MIN_CELLS клеток - ещё поиски, где дальние фишки весят больше (beam с добавками far и pull,
# оценка без цен направлений - even): все варианты BEAM_FAR_VARIANTS (far, pull), остаток каждого - сборкой
# по линиям (быстро), и BEAM_FAR_KEEP лучших доделываются, как остальные поиски (обычное решение остатка,
# переоптимизация); ещё цепочки - застрявший поиск продолжают другие варианты. На 10 x 10 - 15 x 15 обычный поиск
# часто застревает на полпути, а с добавками доходит почти до конца: до +400-1000 F на поле; на 5 x 5 - 6 x 5
# обычно не лучше очень широкого луча, но и почти не дольше
BEAM_FAR_VARIANTS = ((0.1, 0.0), (0.2, 0.0), (0.1, 0.25), (0.2, 0.5))
BEAM_FAR_KEEP = 2
BEAM_FAR_MIN_CELLS = 25
# на поле от BEAM_FAR_HUGE_MIN_CELLS клеток поиски BEAM_FAR_VARIANTS идут ещё и очень широким лучом (как у поиска
# с BEAM_HUGE_STATES расположений), остаток каждого решается как обычно. Такой поиск реже застревает на полпути:
# на 25 полях 6 x 6 - 14 x 14 лучше на всех (6 x 6 +6...+46 F, 7 x 7 - 8 x 8 +21...+86, 10 x 10 - 14 x 14
# +14...+266, в сумме +2 138), поле решается на 1-2 минуты дольше; на 5 x 5 - от 0 до +2 F
BEAM_FAR_HUGE_MIN_CELLS = 36
# очень широким лучом идут ещё и эти варианты (far, pull): на 6 полях 6 x 6 - 10 x 12 из 25 ещё +1...+276 F
# (в сумме +520), поле решается ещё примерно на минуту дольше
BEAM_FAR_HUGE_EXTRA = ((0.3, 0.0), (0.1, 0.5), (0.3, 0.25))
# поле больше BEAM_MAX_CELLS клеток, которое окупается собрать целиком: ещё вариант - края собираются по линиям,
# пока не собранная область (правый нижний угол) не станет не больше MIDDLE_CELLS клеток, а она решается как
# отдельное поле, с лучевыми поисками (solve_middle)
MIDDLE_CELLS = BEAM_MAX_CELLS
# поле от ROUNDS_MIN_CELLS клеток, которое окупается собрать целиком: ещё вариант (solve_rounds) - края собираются
# по линиям, пока не собранная область не станет не больше ROUNDS_CELLS клеток, дальше по очереди: лучевые поиски
# по области как по отдельному полю (варианты ROUNDS_VARIANTS друг за другом, ширина луча до ROUNDS_MAX_WIDTH),
# где они застряли - одна линия сборкой, и снова поиски. На 16 x 16 - 40 x 40 это часто +1 000-3 000 F
# (на 20 x 20 - 10 500 ходов вместо 13 700 при сборке по линиям), но бывает, что поиск на области 25 x 25
# не разгоняется, и тогда лучше середина отдельным полем; на 15 x 15 - до +500-1 400 F при ценах 2 1 1 1,
# а на 12 x 12 - 14 x 14 ничего не дало
ROUNDS_CELLS = 625
ROUNDS_MIN_CELLS = 15 * 15
ROUNDS_VARIANTS = ((0.1, 1.0), (0.2, 1.5), (0.1, 0.25))
ROUNDS_MAX_WIDTH = 2500
# поиски по очереди делаются в нескольких вариантах ROUNDS_RUNS: (во сколько раз луч шире обычного, с области
# скольких клеток начинать поиски). Чем шире луч, тем чаще поиск разгоняется на большой области (и тем дольше
# ищет), но лучший вариант на каждом поле свой: на 21 поле 15 x 15 - 50 x 50 луч в 3 раза шире обычного лучше
# него на 13 (25 x 25: +2 166 F), но бывает и хуже (30 x 30: -1 764); с области 30 x 30 - 35 x 35 он часто
# собирает ещё больше (40 x 40: +4 890 F с 900 клеток, 50 x 50: +1 938 с 1 225), а луч в 6 раз шире - ещё
# +600 ... +3 000 на 7 полях 20 x 20 - 50 x 50 из 8. Область не меньше поля - всё поле: такие варианты
# одинаковы, и из них делается один
ROUNDS_RUNS = ((1, ROUNDS_CELLS), (3, ROUNDS_CELLS), (3, 900), (3, 1225), (6, ROUNDS_CELLS), (6, 900), (6, 1225))
# поиски на большой области застревают, когда свободная клетка упирается в правый нижний угол: фишки тянутся
# за ней влево вверх, а обратно ей идти не через что. Тогда линия сборкой возвращает её назад, но линия стоит
# 2,3-4,4 хода на клетку сокращения суммы расстояний, а сами поиски - 1,5-1,9. Варианты ROUNDS_SWEEP_RUNS
# (ширина, область) сначала пробуют вернуть свободную клетку к первой не стоящей на месте фишке области
# (путь, на котором фишки сдвигаются к местам, как при сборке) и снова пустить поиски: это остаётся, если
# стоит не больше ROUNDS_SWEEP_RATIO хода на клетку сокращения (по ценам ходов), иначе отменяется и
# собирается линия. В одной области - до ROUNDS_SWEEPS возвратов; после ROUNDS_SWEEP_GIVE_UP областей подряд,
# где возврат не окупился (область почти собрана, остались разрозненные перестановки), он больше не пробуется.
# На 31 поле 15 x 15 - 50 x 50 против вариантов без возврата: (6, 1225) +9 951 на 7 полях (50 x 50 +4 507,
# 40 x 40 +3 480), (3, 625) - ещё +404 на 4 других. Вариант с возвратом дольше такого же без него в 1,5-1,6 раза
ROUNDS_SWEEPS = 8
ROUNDS_SWEEP_RATIO = 2.3
ROUNDS_SWEEP_GIVE_UP = 2
ROUNDS_SWEEP_RUNS = ((3, 625), (6, 1225))     # самый долгий - последним (в процессах он начинается первым)
# ещё варианты с возвратом (ширина, область), где свободная клетка возвращается не к первой не стоящей на месте фишке,
# а к той из них, что ближе всех к их центру (среднему по строкам и столбцам): из угла области поиск может идти
# только в одну сторону и снова застревает, а из середины беспорядка - во все. На 11 полях 18 x 18 - 50 x 50 лучше
# на 3 (40 x 40 +1 970 F, 22 x 22 +452, 18 x 18 +145), хуже ни на одном; большое поле решается на 20-30% дольше
ROUNDS_CENTER_RUNS = ((3, 625), (6, 1225))
# поздняя стадия: окно у края области - до стольких линий (_edge_window)
ROUNDS_WINDOW_LINES = 5
# ещё одно решение с окнами - с окнами до стольких линий: окно побольше замыкается раньше и забирает
# беспорядок целиком
ROUNDS_WIDE_WINDOW_LINES = 15
# окно от стольких клеток решается ещё и поисками по очереди с лучом в ROUNDS_WINDOW_SCALE раз шире обычного
# (с окнами до ROUNDS_WINDOW_LINES линий внутри)
ROUNDS_WINDOW_ROUNDS_CELLS = 60
ROUNDS_WINDOW_SCALE = 3
# решения с окнами у каждого варианта поисков по очереди: (наибольшее число линий окна, как решать окно -
# level для _window_moves)
ROUNDS_WINDOWS = ((ROUNDS_WINDOW_LINES, 0), (ROUNDS_WIDE_WINDOW_LINES, 2))
# способы решения (распутывание, лучевые поиски, варианты большого поля) друг от друга не зависят: если
# workers > 1, на поле от PARALLEL_MIN_CELLS клеток они решаются одновременно в отдельных процессах
# (не больше workers), ответ тот же, что по очереди. main.py ставит worker_count(): по числу ядер процессора,
# но не больше, чем помещается в доступную память по WORKER_MEMORY байт на процесс (столько с запасом нужно
# поискам по очереди на больших полях); по умолчанию (при вызове решателя из других программ) - по очереди
# в этом процессе
workers = 1
PARALLEL_MIN_CELLS = 25
WORKER_MEMORY = 2 * 1024**3
# при поиске путей стоимость хода = цена * COST_SCALE + 1: из путей одной цены выбирается самый короткий
# (важно при нулевых ценах, иначе A* превращается в полный перебор)
COST_SCALE = 10**6

# стороны фишки, где может стоять свободная клетка: север (сверху), восток, юг, запад
SIDE_N, SIDE_E, SIDE_S, SIDE_W = range(4)
SIDE_OFFSETS = ((-1, 0), (0, 1), (1, 0), (0, -1))
# фишка едет к свободной клетке, стоящей с этой стороны
TILE_DIR_TO_SIDE = (ud.UP_IVAL, ud.RIGHT_IVAL, ud.DOWN_IVAL, ud.LEFT_IVAL)
# кольцо из 8 клеток вокруг фишки по часовой стрелке: С, СВ, В, ЮВ, Ю, ЮЗ, З, СЗ (сторона s - это клетка 2*s)
RING_OFFSETS = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))
# вид шага свободной клетки по кольцу по часовой стрелке из клетки k в клетку k+1
RING_CW_STEP = (STEP_RIGHT, STEP_DOWN, STEP_DOWN, STEP_LEFT, STEP_LEFT, STEP_UP, STEP_UP, STEP_RIGHT)
OPPOSITE_STEP = (STEP_UP, STEP_DOWN, STEP_LEFT, STEP_RIGHT)


def _report(text, stage=False):
    """Сообщает о ходе решения, если вывод включён (progress)"""
    if progress is not None:
        progress(text, stage)


class Board:
    """Поле с быстрыми операциями над списками Python. Все перемещения записываются в self.moves"""
    # таблицы, которые зависят только от размеров поля и цен ходов (_build_tables), и для каких они
    # (строк, столбцов, цены): последние построенные общие у всех Board с теми же размерами и ценами -
    # на поле 1000 x 1000 их построение занимает 15 секунд
    _tables_key = None
    _tables = None

    def __init__(self, field, costs):
        self.rows, self.cols = field.shape
        self.size = field.size
        key = (self.rows, self.cols, tuple(int(c) for c in costs))
        if Board._tables_key == key:
            self.__dict__.update(Board._tables)
        else:
            self._build_tables(costs)
            Board._tables_key, Board._tables = key, dict(self.__dict__)
        self.cells = field.flatten().tolist()
        self.pos = [0] * self.size      # pos[k] - индекс клетки фишки k
        for idx, v in enumerate(self.cells):
            if v != EMPTY:
                self.pos[v] = idx
        self.blank = self.cells.index(EMPTY)
        self.locked = bytearray(self.size)  # 1 - клетку трогать нельзя (фишка уже собрана)
        self.moves = []                     # [фишка, направление]
        self.barrier = 0                    # ходы до этого номера не сокращаются (для отката попыток)
        # наибольшая добавка к стоимости шага свободной клетки, который сдвигает другую фишку от её места
        # (по номеру клетки, где эта фишка должна стоять; см. _away_penalty). 2 - только выбор из путей
        # одной цены (цены в поиске - цена * COST_SCALE + 1)
        self.away = [2] * self.size
        # рабочие массивы для A*, чтобы не создавать их заново
        self._stamp = 0
        self._seen = [0] * self.size
        self._g = [0] * self.size
        self._par = [0] * self.size
        self._jseen = [0] * (4*self.size)   # то же для совместного поиска (фишка, сторона свободной клетки)
        self._jg = [0] * (4*self.size)
        self._jpar = [0] * (4*self.size)
        self._jact = [None] * (4*self.size)

    def _build_tables(self, costs):
        """Соседи клеток, цены ходов, оценки путей фишек и переходы свободной клетки вокруг фишки"""
        self.row_of = [i // self.cols for i in range(self.size)]
        self.col_of = [i % self.cols for i in range(self.size)]
        self.nbrs = []                      # соседи клетки: (индекс, вид шага)
        for i in range(self.size):
            r, c = self.row_of[i], self.col_of[i]
            nb = []
            if r+1 < self.rows:
                nb.append((i+self.cols, STEP_DOWN))
            if r > 0:
                nb.append((i-self.cols, STEP_UP))
            if c+1 < self.cols:
                nb.append((i+1, STEP_RIGHT))
            if c > 0:
                nb.append((i-1, STEP_LEFT))
            self.nbrs.append(nb)

        cost_of = {d: int(costs[ud.intdir2costidx[d]]) for d in ud.intdir2costidx}
        self.move_cost = cost_of            # стоимость хода фишки по направлению
        route_cost = {d: c*COST_SCALE + 1 for d, c in cost_of.items()}
        self.route_cost = route_cost        # стоимость хода для поиска путей
        self.reward = ud.TILE_REWARD * COST_SCALE   # выигрыш за фишку в тех же единицах
        # стоимость шага свободной клетки = стоимость хода фишки, которая едет ей навстречу
        self.blank_costs = tuple(route_cost[d] for d in TILE_DIR_FOR_BLANK_STEP)
        cu, cd, cl, cr = (route_cost[d] for d in (ud.UP_IVAL, ud.DOWN_IVAL, ud.LEFT_IVAL, ud.RIGHT_IVAL))
        # оценка стоимости сдвига фишки на 1 клетку по прямой: сам ход + обход свободной клетки вокруг фишки
        self.push_costs = (cd + cl + cr + 2*cu,     # вниз: свободная клетка обходит фишку снизу наверх
                           cu + cl + cr + 2*cd,     # вверх
                           cr + cu + cd + 2*cl,     # вправо
                           cl + cu + cd + 2*cr)     # влево

        # нижняя оценка стоимости шага фишки, если свободная клетка уже за ней (шаг с поворотом, «лесенка»):
        # сам ход + 2 хода свободной клетки, чтобы встать перед фишкой
        self.step_lb_v = cu + cd + min(cl, cr)
        self.step_lb_h = cl + cr + min(cu, cd)
        # оценка для A* по фишке: пары шагов «по вертикали + по горизонтали» идут лесенкой,
        # лишние шаги по одной оси - по прямой (или лесенкой с отходом в сторону и обратно, если это дешевле)
        pair = self.step_lb_v + self.step_lb_h
        self.excess_costs = tuple(min(push, pair) for push in self.push_costs)  # вниз, вверх, вправо, влево
        self.pair_cost = pair
        # оценки пути фишки по смещению (место - клетка фишки): индекс смещения от клетки x до клетки u -
        # key[u] - key[x] + off
        width = 2*self.cols + 1
        self._key = [self.row_of[i]*width + self.col_of[i] for i in range(self.size)]
        self._off = self.rows*width + self.cols
        dr = np.arange(-self.rows, self.rows+1, dtype=np.int64).reshape(-1, 1)
        dc = np.arange(-self.cols, self.cols+1, dtype=np.int64).reshape(1, -1)
        a, b = np.abs(dr), np.abs(dc)
        ex_down, ex_up, ex_right, ex_left = self.excess_costs
        est = np.where(a >= b, b*pair + (a-b)*np.where(dr > 0, ex_down, ex_up),
                       a*pair + (b-a)*np.where(dc > 0, ex_right, ex_left)).ravel()
        self._est = est.tolist()
        # добавка за сдвиг фишки по виду шага свободной клетки и смещению: изменение оценки пути фишки + dmax,
        # от 0 (шаг к месту вдоль главной оси) до 2 * dmax (шаг от места вдоль главной оси), делится на 2 * dmax
        # (шаг свободной клетки вниз - фишка едет вверх, смещение по строкам растёт на 1, и т.д.)
        dmax = max(self.excess_costs)
        self._pen_norm = 2*dmax
        self._pen = []
        for shift in (width, -width, 1, -1):
            diff = np.zeros_like(est)   # на краях таблицы не нужна: смещение фишки там не бывает
            if shift > 0:
                diff[:-shift] = est[shift:] - est[:-shift]
            else:
                diff[-shift:] = est[:shift] - est[-shift:]
            self._pen.append((diff + dmax).tolist())
        self.tile_side_costs = tuple(route_cost[d] for d in TILE_DIR_TO_SIDE)
        # переходы свободной клетки вокруг фишки со стороны s1 на сторону s2 по часовой стрелке и против:
        # (номера клеток кольца, стоимость) и шаги (номер клетки кольца, куда шагает свободная клетка; вид шага)
        self.relocations = [[[] for _ in range(4)] for _ in range(4)]
        self.relocation_steps = [[[] for _ in range(4)] for _ in range(4)]
        for s1 in range(4):
            for s2 in range(4):
                if s1 == s2:
                    continue
                for turn in (1, -1):
                    steps, cost, k = [], 0, 2*s1
                    while k != 2*s2:
                        k2 = (k + turn) % 8
                        kind = RING_CW_STEP[k] if turn == 1 else OPPOSITE_STEP[RING_CW_STEP[k2]]
                        cost += self.blank_costs[kind]
                        steps.append((k2, kind))
                        k = k2
                    self.relocations[s1][s2].append((tuple(k for k, _ in steps), cost))
                    self.relocation_steps[s1][s2].append(tuple(steps))
        # лучший переход свободной клетки со стороны s1 на сторону s2: варианты (маска клеток кольца, стоимость, способ)
        self.relocation_masks = [[sorted(((sum(1 << k for k in ring), cost, way)
                                          for way, (ring, cost) in enumerate(self.relocations[s1][s2])),
                                         key=lambda v: v[1]) if s1 != s2 else [] for s2 in range(4)] for s1 in range(4)]
        # шаги переходов по кольцу в виде 4*k + kind и самые дешёвые переходы со стороны s1 по свободному
        # целиком кольцу: [(s2, стоимость, способ, шаги)]
        self._ring_step_keys = [[tuple(tuple(4*k + kind for k, kind in steps) for steps in self.relocation_steps[s1][s2])
                                 for s2 in range(4)] for s1 in range(4)]
        self._full_ring_plan = [[(s2, self.relocation_masks[s1][s2][0][1], self.relocation_masks[s1][s2][0][2],
                                  self._ring_step_keys[s1][s2][self.relocation_masks[s1][s2][0][2]])
                                 for s2 in range(4) if s2 != s1] for s1 in range(4)]
        # 8 клеток кольца вокруг каждой клетки (-1 - за краем поля)
        r = np.repeat(np.arange(self.rows), self.cols)
        c = np.tile(np.arange(self.cols), self.rows)
        ring = [np.where((r+dr >= 0) & (r+dr < self.rows) & (c+dc >= 0) & (c+dc < self.cols),
                         (r+dr)*self.cols + c+dc, -1).tolist() for dr, dc in RING_OFFSETS]
        self.ring_cells = list(zip(*ring))

    # ---------------------------------------- базовые операции ----------------------------------------
    def step_blank(self, j):
        """Свободная клетка переходит в соседнюю клетку j, фишка из j едет в свободную клетку"""
        z = self.blank
        tile = self.cells[j]
        self.cells[z] = tile
        self.pos[tile] = z
        self.cells[j] = EMPTY
        self.blank = j
        if self.row_of[j] != self.row_of[z]:
            direction = ud.UP_IVAL if z < j else ud.DOWN_IVAL
        else:
            direction = ud.LEFT_IVAL if z < j else ud.RIGHT_IVAL
        if len(self.moves) > self.barrier and self.moves[-1][0] == tile and self.moves[-1][1] == OPPOSITE_DIR[direction]:
            self.moves.pop()    # фишка вернулась обратно - оба хода не нужны
        else:
            self.moves.append([tile, direction])

    def _astar(self, start, target, step_costs, shift_penalty=False):
        """Самый дешёвый путь по незакреплённым клеткам от start до target (без start).
        step_costs - стоимости шага вниз, вверх, вправо, влево. Эвристика - взвешенное манхэттенское расстояние.
        shift_penalty - это путь свободной клетки, и к шагу, сдвигающему фишку от её места, прибавляется self.away"""
        if start == target:
            return []
        c_down, c_up, c_right, c_left = step_costs
        row_of, col_of, nbrs, locked = self.row_of, self.col_of, self.nbrs, self.locked
        tr, tc = row_of[target], col_of[target]
        self._stamp += 1
        st, seen, g, par = self._stamp, self._seen, self._g, self._par

        def h(i):
            dr, dc = tr - row_of[i], tc - col_of[i]
            return (dr*c_down if dr > 0 else -dr*c_up) + (dc*c_right if dc > 0 else -dc*c_left)

        seen[start], g[start] = st, 0
        heap = [(h(start), 0, start)]
        while heap:
            _, neg_g, i = heapq.heappop(heap)
            gi = -neg_g
            if gi > g[i]:
                continue    # устаревшая запись
            if i == target:
                break
            for j, kind in nbrs[i]:
                if locked[j]:
                    continue
                gj = gi + step_costs[kind]
                if shift_penalty:
                    gj += self._away_penalty(j, kind)
                if seen[j] != st or gj < g[j]:
                    seen[j], g[j], par[j] = st, gj, i
                    heapq.heappush(heap, (gj + h(j), -gj, j))   # при равных f сначала более глубокие
        else:
            raise RuntimeError(f'Нет пути из клетки {start} в клетку {target}')
        path = []
        i = target
        while i != start:
            path.append(i)
            i = par[i]
        path.reverse()
        return path

    def _away_penalty(self, j, kind):
        """Добавка к стоимости шага свободной клетки в j (вид шага kind) за сдвиг фишки из j.
        Пропорциональна изменению оценки пути фишки до места: self.away (для клетки, где должна стоять фишка) -
        за шаг от места вдоль главной оси (по ней фишка пойдёт по прямой, 5 ходов на клетку), 0 - за шаг
        к месту вдоль неё; шаги вбок меняют оценку мало (прямой шаг заменяется «лесенкой»), добавка
        за них около половины. Та же формула встроена в _blank_paths и _joint_astar_box."""
        u = self.cells[j] - 1   # клетка, где должна стоять фишка из j
        return self.away[u] * self._pen[kind][self._key[u] - self._key[j] + self._off] // self._pen_norm

    def route_blank(self, target):
        """Ведёт свободную клетку в target, не трогая закреплённые клетки"""
        for j in self._astar(self.blank, target, self.blank_costs, True):
            self.step_blank(j)

    def move_tile(self, tile, target, budget=None):
        """Ведёт фишку в клетку target, не трогая закреплённые клетки.
        budget - предел стоимости (в единицах поиска путей): если дешевле не получается, RuntimeError"""
        plan = self._plan_tile(tile, target, budget)
        if plan is not None:
            for j in plan:
                self.step_blank(j)
            return
        if budget is not None:
            raise RuntimeError(f'Фишку {tile} не довести до клетки {target} дешевле {budget}')
        # запасной путь: фишка идёт по своему пути, свободная клетка каждый раз обходит её как может
        for nxt in self._astar(self.pos[tile], target, self.push_costs):
            cur = self.pos[tile]
            self.locked[cur] = 1    # свободная клетка обходит фишку, не сдвигая её
            self.route_blank(nxt)
            self.locked[cur] = 0
            self.step_blank(cur)

    def _free_side_cells(self, x):
        """Соседние с x незакреплённые клетки: [(сторона, индекс клетки)]"""
        r, c = self.row_of[x], self.col_of[x]
        out = []
        for s, (dr, dc) in enumerate(SIDE_OFFSETS):
            rr, cc = r+dr, c+dc
            if 0 <= rr < self.rows and 0 <= cc < self.cols and not self.locked[rr*self.cols + cc]:
                out.append((s, rr*self.cols + cc))
        return out

    def _plan_tile(self, tile, target, budget=None):
        """План перемещения фишки в target: список клеток, куда по очереди шагает свободная клетка.
        Свободная клетка подходит к одной из сторон фишки, затем ищется самый дешёвый путь в пространстве
        (клетка фишки, сторона свободной клетки): фишка шагает в свободную клетку или свободная клетка
        переходит на другую сторону по кольцу из 8 клеток вокруг фишки. Так находятся «лесенки»
        (шаг с поворотом дешевле шага по прямой). Поиск начинается сразу со всех сторон, к которым может
        подойти свободная клетка, с ценой подхода: так выбирается сторона, выгодная для всего пути.
        None, если такого пути нет."""
        x0 = self.pos[tile]
        if x0 == target:
            return []
        sides = self._free_side_cells(x0)
        if not sides:
            return None
        self.locked[x0] = 1     # свободная клетка подходит, не сдвигая фишку
        try:
            approaches = self._blank_paths([cell for _, cell in sides])
        finally:
            self.locked[x0] = 0
        starts = [(s, approaches[cell][0]) for s, cell in sides if cell in approaches]
        if not starts:
            return None
        found = self._joint_astar(x0, starts, target, budget)
        if found is None:
            return None
        side, steps = found
        return approaches[x0 + SIDE_OFFSETS[side][0]*self.cols + SIDE_OFFSETS[side][1]][1] + steps

    def _blank_paths(self, targets):
        """Самые дешёвые пути свободной клетки по незакреплённым клеткам до каждой из клеток targets.
        Возвращает {клетка: (стоимость, путь)} для достижимых. Оценка для A* - расстояние до
        прямоугольника, охватывающего все цели (не больше расстояния до любой из них)."""
        start = self.blank
        step_costs = self.blank_costs
        c_down, c_up, c_right, c_left = step_costs
        row_of, col_of, nbrs, locked = self.row_of, self.col_of, self.nbrs, self.locked
        rmin, rmax = min(row_of[t] for t in targets), max(row_of[t] for t in targets)
        cmin, cmax = min(col_of[t] for t in targets), max(col_of[t] for t in targets)

        def h(i):
            r, c = row_of[i], col_of[i]
            return ((rmin-r)*c_down if r < rmin else (r-rmax)*c_up if r > rmax else 0) + \
                   ((cmin-c)*c_right if c < cmin else (c-cmax)*c_left if c > cmax else 0)

        remaining = set(targets)
        cells, away, pen, key, off, norm = self.cells, self.away, self._pen, self._key, self._off, self._pen_norm
        self._stamp += 1
        st, seen, g, par = self._stamp, self._seen, self._g, self._par
        seen[start], g[start] = st, 0
        heap = [(h(start), 0, start)]
        found = []
        while heap and remaining:
            _, neg_g, i = heapq.heappop(heap)
            gi = -neg_g
            if gi > g[i]:
                continue
            if i in remaining:
                remaining.discard(i)
                found.append(i)
            for j, kind in nbrs[i]:
                if locked[j]:
                    continue
                u = cells[j] - 1    # добавка за сдвиг фишки из j, как в _away_penalty
                gj = gi + step_costs[kind] + away[u] * pen[kind][key[u] - key[j] + off] // norm
                if seen[j] != st or gj < g[j]:
                    seen[j], g[j], par[j] = st, gj, i
                    heapq.heappush(heap, (gj + h(j), -gj, j))
        out = {}
        for t in found:
            path = []
            i = t
            while i != start:
                path.append(i)
                i = par[i]
            path.reverse()
            out[t] = (g[t], path)
        return out

    def route_estimate(self, x, target):
        """Оценка стоимости перемещения фишки из x в target на свободном поле (без подвода свободной клетки):
        пары шагов по вертикали и горизонтали - «лесенкой», остаток по главной оси - по прямой"""
        return self._est[self._key[target] - self._key[x] + self._off]

    def _joint_astar(self, x0, starts, target, budget=None):
        """A* по состояниям (клетка фишки, сторона свободной клетки). starts - [(сторона, цена подхода)].
        Возвращает (сторона, с которой начат путь, шаги свободной клетки) или None.
        Сначала фишке разрешено ходить только внутри прямоугольника вокруг старта и цели с запасом в 1 клетку."""
        r0, c0, tr, tc = self.row_of[x0], self.col_of[x0], self.row_of[target], self.col_of[target]
        box = (min(r0, tr)-1, max(r0, tr)+1, min(c0, tc)-1, max(c0, tc)+1)
        found = self._joint_astar_box(x0, starts, target, box, budget)
        if found is None:
            found = self._joint_astar_box(x0, starts, target, (0, self.rows-1, 0, self.cols-1), budget)
        return found

    def _joint_astar_box(self, x0, starts, target, box, budget=None):
        cols, row_of, col_of = self.cols, self.row_of, self.col_of
        rmin, rmax, cmin, cmax = box
        side_cost, relocations = self.tile_side_costs, self.relocations
        est, key, off = self._est, self._key, self._off
        tkey = key[target] + off     # оценка пути фишки из клетки x - est[tkey - key[x]]
        ring_cells, full_plan, cells, away, pen, norm = \
            self.ring_cells, self._full_ring_plan, self.cells, self.away, self._pen, self._pen_norm
        side_delta = [dr*cols + dc for dr, dc in SIDE_OFFSETS]
        self._stamp += 1
        st, seen, g, par, act = self._stamp, self._jseen, self._jg, self._jpar, self._jact
        reloc_cache = {}    # клетка фишки -> кольцо вокруг неё (_ring_state)
        detour_cache = {}   # состояние -> обходы свободной клетки вокруг фишки, если кольцо перекрыто

        h0 = est[tkey - key[x0]]
        heap = []
        for s0, g0 in starts:
            state = x0*4 + s0
            seen[state], g[state], par[state], act[state] = st, g0, -1, None
            heap.append((g0 + h0, -g0, state))
        heapq.heapify(heap)
        goal = -1
        # оценка может превышать точную стоимость на первом шаге (свободная клетка уже перед фишкой), отсюда запас
        budget = float('inf') if budget is None else budget + self.pair_cost
        while heap:
            f, neg_g, state = heapq.heappop(heap)
            if f > budget:
                break       # дешевле предела пути нет
            gs = -neg_g
            if gs > g[state]:
                continue
            x, s = state >> 2, state & 3
            if x == target:
                goal = state
                break
            rc = reloc_cache.get(x)
            if rc is None:
                rc = reloc_cache[x] = self._ring_state(x)
            # фишка шагает в свободную клетку, свободная клетка оказывается с противоположной стороны
            nx = x + side_delta[s]
            transitions = [(nx*4 + ((s+2) & 3), side_cost[s], -1)]
            # свободная клетка переходит на другую сторону фишки (самым дешёвым свободным путём по кольцу)
            blocked = False
            fm, step_pen = rc
            if fm == 255:   # кольцо свободно целиком (чаще всего): готовые самые дешёвые пути
                ring = ring_cells[x]
                for s2, cost, way, ring_steps in full_plan[s]:
                    for kk in ring_steps:
                        p = step_pen[kk]
                        if p < 0:   # как в _away_penalty
                            y = ring[kk >> 2]
                            u = cells[y] - 1
                            p = step_pen[kk] = away[u] * pen[kk & 3][key[u] - key[y] + off] // norm
                        cost += p
                    transitions.append((x*4 + s2, cost, way))
            else:
                for s2, cost, way in self._ring_relocations(x, s, rc):
                    if way < 0:
                        blocked = True
                    else:
                        transitions.append((x*4 + s2, cost, way))
            if blocked:     # кольцо перекрыто закреплёнными клетками: обход пошире
                detours = detour_cache.get(state)
                if detours is None:
                    detours = detour_cache[state] = self._detours(x, s)
                for s2, (cost, path) in detours.items():
                    transitions.append((x*4 + s2, cost, path))
            for nstate, cost, action in transitions:
                ng = gs + cost
                if seen[nstate] != st or ng < g[nstate]:
                    nxx = nstate >> 2
                    nr, nc = row_of[nxx], col_of[nxx]
                    if not (rmin <= nr <= rmax and cmin <= nc <= cmax):
                        continue
                    seen[nstate], g[nstate], par[nstate], act[nstate] = st, ng, state, action
                    heapq.heappush(heap, (ng + est[tkey - key[nxx]], -ng, nstate))
        if goal < 0:
            return None

        steps = []  # восстанавливаем шаги свободной клетки с конца
        state = goal
        while par[state] != -1:
            prev, action = par[state], act[state]
            x, s = prev >> 2, prev & 3
            if action == -1:
                steps.append(x)     # свободная клетка встаёт на место фишки
            elif type(action) is tuple:
                steps.extend(reversed(action))
            else:
                r, c = row_of[x], col_of[x]
                ring, _ = relocations[s][state & 3][action]
                for k in reversed(ring):
                    dr, dc = RING_OFFSETS[k]
                    steps.append((r+dr)*cols + c+dc)
            state = prev
        steps.reverse()
        return state & 3, steps

    def _ring_state(self, x):
        """Кольцо вокруг фишки в клетке x для _joint_astar_box: (маска незакреплённых клеток кольца,
        добавки за шаг свободной клетки в клетку кольца k видом шага kind - индекс 4*k + kind, -1 - ещё не считана)"""
        ring, locked = self.ring_cells[x], self.locked
        fm = 0
        for k, y in enumerate(ring):
            if y >= 0 and not locked[y]:
                fm |= 1 << k
        return fm, [-1] * 32

    def _ring_relocations(self, x, s, rc):
        """Переходы свободной клетки со стороны s фишки в клетке x на другие свободные стороны по кольцу,
        когда часть кольца закреплена (свободное целиком кольцо _joint_astar_box разбирает сам):
        [(сторона, стоимость с добавками за сдвиг фишек кольца, способ)], способ -1 - свободного пути
        по кольцу нет. rc - _ring_state(x)"""
        fm, step_pen = rc
        ring, cells, away = self.ring_cells[x], self.cells, self.away
        pen, key, off, norm = self._pen, self._key, self._off, self._pen_norm
        out = []
        plans = []
        for s2 in range(4):
            if s2 == s or not (fm >> (2*s2)) & 1:
                continue
            for mask, cost, way in self.relocation_masks[s][s2]:
                if fm & mask == mask:
                    plans.append((s2, cost, way, self._ring_step_keys[s][s2][way]))
                    break
            else:
                out.append((s2, 0, -1))
        for s2, cost, way, steps in plans:
            for kk in steps:
                p = step_pen[kk]
                if p < 0:   # как в _away_penalty
                    y = ring[kk >> 2]
                    u = cells[y] - 1
                    kind = kk & 3
                    p = step_pen[kk] = away[u] * pen[kind][key[u] - key[y] + off] // norm
                cost += p
            out.append((s2, cost, way))
        return out

    def _detours(self, x, s):
        """Самые дешёвые пути свободной клетки со стороны s фишки x на другие её стороны, не сдвигая фишку.
        Ищутся в квадрате радиуса 2 вокруг x, а если какая-то сторона так недостижима - радиуса 5.
        {сторона: (стоимость, клетки пути)}"""
        ring = self.ring_cells[x]
        goals = {ring[2*s2]: s2 for s2 in range(4) if s2 != s and ring[2*s2] >= 0 and not self.locked[ring[2*s2]]}
        out = self._window_paths(x, ring[2*s], goals, 2)
        if len(out) < len(goals):
            out = self._window_paths(x, ring[2*s], goals, 5)
        return out

    def _window_paths(self, x, start, goals, radius):
        row_of, col_of, locked, nbrs, step_costs = self.row_of, self.col_of, self.locked, self.nbrs, self.blank_costs
        r, c = row_of[x], col_of[x]
        rlo, rhi, clo, chi = r-radius, r+radius, c-radius, c+radius
        self._stamp += 1
        st, seen, dist, par = self._stamp, self._seen, self._g, self._par
        seen[start], dist[start] = st, 0
        was_locked, locked[x] = locked[x], 1   # фишка стоит на месте
        heap = [(0, start)]
        out = {}
        left = len(goals)
        while heap:
            d, i = heapq.heappop(heap)
            if d > dist[i]:
                continue
            if i in goals:
                path = []
                j = i
                while j != start:
                    path.append(j)
                    j = par[j]
                out[goals[i]] = (d, tuple(reversed(path)))
                left -= 1
                if not left:
                    break
            for j, kind in nbrs[i]:
                if locked[j]:
                    continue
                rj, cj = row_of[j], col_of[j]
                if rj < rlo or rj > rhi or cj < clo or cj > chi:
                    continue
                nd = d + step_costs[kind]
                if seen[j] != st or nd < dist[j]:
                    seen[j], dist[j], par[j] = st, nd, i
                    heapq.heappush(heap, (nd, j))
        locked[x] = was_locked
        return out

    def _search_tokens(self, cells, goal):
        """Дейкстра внутри небольшого набора клеток по состоянию (позиции отслеживаемых фишек, свободная клетка).
        goal - {фишка: клетка}. Остальные фишки внутри cells не важны. Применяет найденные перемещения."""
        cell_set = set(cells)
        tiles = list(goal)
        start = tuple(self.pos[t] for t in tiles) + (self.blank,)
        target = tuple(goal[t] for t in tiles)
        dist = {start: 0}
        parent = {start: None}
        heap = [(0, start)]
        while heap:
            d, state = heapq.heappop(heap)
            if d > dist[state]:
                continue
            if state[:-1] == target:
                break
            z = state[-1]
            for j, kind in self.nbrs[z]:
                if j not in cell_set:
                    continue
                nxt = tuple(z if p == j else p for p in state[:-1]) + (j,)
                nd = d + self.blank_costs[kind]
                if nd < dist.get(nxt, nd+1):
                    dist[nxt] = nd
                    parent[nxt] = state
                    heapq.heappush(heap, (nd, nxt))
        else:
            raise RuntimeError('Перебор в окне не нашёл решения')
        path = []
        while parent[state] is not None:
            path.append(state[-1])
            state = parent[state]
        for j in reversed(path):
            self.step_blank(j)

    # ---------------------------------------- сборка ----------------------------------------
    def solve_line(self, cell, length):
        """Собирает линию (ряд или столбец) края оставшейся области.
        cell(i, j) - индекс клетки: j - номер клетки вдоль линии, i - глубина внутрь области (0 - сама линия).
        Несобранная часть линии - всегда один отрезок: фишка ставится в его левый или правый конец,
        где по оценке дешевле. Одиночную клетку между собранными заполнить нельзя (свободная клетка
        не может в неё войти, пока фишка стоит под ней), поэтому две последние соседние клетки
        заполняются поворотом."""
        lo, hi = 0, length-1
        while hi - lo > 1:
            j = min((lo, hi), key=lambda k: self._placement_estimate(cell(0, k)))
            target = cell(0, j)
            self.move_tile(target+1, target)    # в клетке с индексом k должна стоять фишка k+1
            self.locked[target] = 1
            if j == lo:
                lo += 1
            else:
                hi -= 1
        self._solve_pair(cell, lo, length)

    def _placement_estimate(self, target):
        """Оценка стоимости установки фишки в клетку target: подвод свободной клетки + путь фишки"""
        x = self.pos[target+1]
        if x == target:
            return 0
        return self._wdist(self.blank, x, self.blank_costs) + self.route_estimate(x, target)

    def _solve_pair(self, cell, j, length):
        """Две последние соседние клетки линии t1 = (0, j) и t2 = (0, j+1): с обеих сторон от них
        уже собранные клетки или край. Фишки a (в t1) и b (в t2) ставятся поворотом.
        Пробуются оба способа, остаётся более дешёвый:
        - a в t2, b под неё, свободная клетка в t1, затем a в t1, b в t2;
        - b в t1, a под неё, свободная клетка в t2, затем b в t2, a в t1."""
        t1, t2 = cell(0, j), cell(0, j+1)
        a, b = t1+1, t2+1
        if self.pos[a] == t1 and self.pos[b] == t2:
            self.locked[t1] = self.locked[t2] = 1
            return
        under_t1, under_t2 = cell(1, j), cell(1, j+1)
        window = [t1, t2] + [cell(i, k) for i in (1, 2) for k in range(max(0, j-1), min(length, j+3))]
        variants = ((a, t2, under_t2, b, t1, under_t1), (b, t1, under_t1, a, t2, under_t2))
        best = None
        for k, variant in enumerate(variants):
            snap = self._snapshot()
            self._last_two_rotation(*variant, window, {a: t1, b: t2})
            cost = self._cost_since(snap)
            if best is None or cost < best[0]:
                best = (cost, k)
            self._restore(snap)
        self._last_two_rotation(*variants[best[1]], window, {a: t1, b: t2})
        self.locked[t1] = self.locked[t2] = 1

    def _last_two_rotation(self, first, x, under_x, second, y, under_y, window, goal):
        """first ставится в x, second - под неё (under_x), свободная клетка идёт в y, затем first едет в y,
        second - в x. Клетка y при этом тупик (с двух сторон собранные x и соседняя клетка линии),
        поэтому если second застряла в y, остаток решается перебором в окне вокруг пары."""
        self.move_tile(first, x)
        self.locked[x] = 1
        if self.blank == y and self.cells[under_y] != second:
            self.step_blank(under_y)    # выводим свободную клетку из тупика y
        if self.pos[second] != y and self.blank != y:
            self.locked[y] = 1
            self.move_tile(second, under_x)
            self.locked[y] = 0
            self.locked[under_x] = 1
            self.route_blank(y)
            self.locked[under_x] = 0
            self.step_blank(x)          # first едет в y
            self.step_blank(under_x)    # second едет в x
        else:   # second в тупике: перебор в окне вокруг пары
            self.locked[x] = 0
            if self.blank != y:
                self.locked[x] = self.locked[y] = 1
                self.route_blank(under_y)
                self.locked[x] = self.locked[y] = 0
            self._search_tokens(window, goal)
        self.locked[x] = 0

    def _snapshot(self):
        """Запоминает состояние, чтобы попробовать вариант и откатить его: закреплённые клетки, число ходов
        и границу сокращения ходов. Ходы после снимка не сокращаются с ходами до него, поэтому _restore
        возвращает поле, отменяя их с конца (копия всего поля на 1000 x 1000 стоила 20 мс на попытку)"""
        snap = (bytes(self.locked), len(self.moves), self.barrier)
        self.barrier = len(self.moves)
        return snap

    def _restore(self, snap):
        cells, pos = self.cells, self.pos
        for tile, _ in reversed(self.moves[snap[1]:]):  # фишка возвращается в клетку, где сейчас свободная
            z, x = self.blank, pos[tile]
            cells[z], pos[tile], cells[x], self.blank = tile, z, EMPTY, x
        del self.moves[snap[1]:]
        self.locked = bytearray(snap[0])
        self.barrier = snap[2]

    def _cost_since(self, snap):
        """Стоимость ходов после снимка (в единицах поиска путей)"""
        return sum(self.route_cost[d] for _, d in self.moves[snap[1]:])

    def _wdist(self, a, b, step_costs):
        """Взвешенное манхэттенское расстояние от клетки a до клетки b"""
        c_down, c_up, c_right, c_left = step_costs
        dr, dc = self.row_of[b] - self.row_of[a], self.col_of[b] - self.col_of[a]
        return (dr*c_down if dr > 0 else -dr*c_up) + (dc*c_right if dc > 0 else -dc*c_left)

    def apply_moves(self, moves):
        """Повторяет готовые перемещения [фишка, направление]"""
        for tile, _ in moves:
            self.step_blank(self.pos[tile])     # фишка соседствует со свободной клеткой и едет в неё

    def place_cheap_tiles(self, pay_travel=True):
        """Жадно ставит на места по одной фишке, пока находятся такие, что окупаются (дешевле 100).
        Фишки на своих местах закрепляются. Каждый раз берётся фишка с наименьшей оценкой стоимости:
        подвести свободную клетку к фишке + довести фишку до места.
        pay_travel=True: подвод свободной клетки тоже должен окупиться этой фишкой.
        pay_travel=False: подвод не учитывается в окупаемости, так свободная клетка может уйти
        к дальней группе дешёвых фишек (лишний хвост потом отрежет выбор лучшего префикса).
        Если установка не окупилась или фишка застряла, попытка откатывается и фишка больше не рассматривается."""
        for i in range(self.size - 1):
            if self.cells[i] == i+1:
                self.locked[i] = 1
        in_place = self.locked.count(1)     # для вывода хода решения
        min_step = min(self.step_lb_v, self.step_lb_h)
        # кандидаты разложены по квадратам GREEDY_BLOCK x GREEDY_BLOCK поля: квадраты просматриваются по
        # возрастанию оценки подвода свободной клетки, пока она не превысит лучшую найденную оценку
        size = GREEDY_BLOCK
        blocks_in_row = (self.cols + size - 1) // size
        block_of = [(self.row_of[i] // size) * blocks_in_row + self.col_of[i] // size for i in range(self.size)]
        blocks = [set() for _ in range(((self.rows + size - 1) // size) * blocks_in_row)]
        where = {}
        for t in range(1, self.size):
            if not self.locked[t-1] and min_step * self._manhattan(self.pos[t], t-1) < self.reward:
                where[t] = block_of[self.pos[t]]
                blocks[where[t]].add(t)
        c_down, c_up, c_right, c_left = self.blank_costs
        while True:
            zr, zc = self.row_of[self.blank], self.col_of[self.blank]
            order = []
            for k, tiles in enumerate(blocks):
                if tiles:
                    r0, c0 = (k // blocks_in_row) * size, (k % blocks_in_row) * size
                    r1, c1 = min(self.rows, r0 + size) - 1, min(self.cols, c0 + size) - 1
                    order.append((((r0-zr)*c_down if zr < r0 else (zr-r1)*c_up if zr > r1 else 0) +
                                  ((c0-zc)*c_right if zc < c0 else (zc-c1)*c_left if zc > c1 else 0), k))
            order.sort()
            best_tile, best_est, best_travel = None, None, 0
            for bound, k in order:
                if best_est is not None and bound > best_est:
                    break
                for t in blocks[k]:
                    if self.locked[t-1]:
                        continue
                    push = self.route_estimate(self.pos[t], t-1)
                    travel = self._wdist(self.blank, self.pos[t], self.blank_costs)
                    if (push + travel if pay_travel else push) >= self.reward:
                        continue
                    if best_est is None or push + travel < best_est or push + travel == best_est and t < best_tile:
                        best_tile, best_est, best_travel = t, push + travel, travel
            if best_tile is None:
                break
            blocks[where.pop(best_tile)].discard(best_tile)
            snap = self._snapshot()
            try:
                self.move_tile(best_tile, best_tile-1, self.reward + (0 if pay_travel else best_travel))
                spent = self._cost_since(snap)
                placed = True
            except RuntimeError:
                placed = False
            moved = {tile for tile, _ in self.moves[snap[1]:]}
            if placed and spent - (0 if pay_travel else best_travel) < self.reward:
                for tile in moved:    # закрепляем и те, что попали на место попутно
                    if self.pos[tile] == tile-1 and not self.locked[tile-1]:
                        self.locked[tile-1] = 1
                        in_place += 1
                self.barrier = snap[2]
                _report(f'на местах {in_place}, ходов {len(self.moves)}')
            else:
                self._restore(snap)
            for tile in moved:      # сдвинутые кандидаты - в квадраты, где они теперь стоят
                k = where.get(tile)
                if k is not None and block_of[self.pos[tile]] != k:
                    blocks[k].discard(tile)
                    where[tile] = block_of[self.pos[tile]]
                    blocks[where[tile]].add(tile)

    def route_distance(self):
        """Сумма расстояний фишек до мест по ценам ходов фишек (в единицах поиска путей)"""
        cols, rc = self.cols, self.route_cost
        c_up, c_down, c_left, c_right = (rc[d] for d in (ud.UP_IVAL, ud.DOWN_IVAL, ud.LEFT_IVAL, ud.RIGHT_IVAL))
        total = 0
        for i, t in enumerate(self.cells):
            if t != EMPTY:
                dr, dc = (t-1) // cols - i // cols, (t-1) % cols - i % cols
                total += (dr*c_down if dr > 0 else -dr*c_up) + (dc*c_right if dc > 0 else -dc*c_left)
        return total

    def single_tiles_bound(self):
        """Сумма выгод фишек, если ставить каждую отдельно по оценке пути без подвода свободной клетки:
        100 за стоящую на месте, 100 - оценка пути за остальные, если это больше нуля"""
        total = 0
        for t in range(1, self.size):
            total += max(0, self.reward - self.route_estimate(self.pos[t], t-1))
        return total // COST_SCALE

    def _manhattan(self, a, b):
        return abs(self.row_of[a] - self.row_of[b]) + abs(self.col_of[a] - self.col_of[b])

    def solve_final_block(self, r0, c0):
        """Перебор всех расположений последнего блока (правый нижний угол) с максимумом 100 * P - стоимость"""
        cells = [r*self.cols + c for r in range(r0, self.rows) for c in range(c0, self.cols)]
        index_of = {cell: k for k, cell in enumerate(cells)}
        start = tuple(self.cells[i] for i in cells)

        def score(state):
            return self.reward * sum(1 for k, v in enumerate(state) if v == cells[k]+1)

        dist = {start: 0}
        parent = {start: None}
        best_state, best_val = start, score(start)
        heap = [(0, start)]
        while heap:
            d, state = heapq.heappop(heap)
            if d > dist[state]:
                continue
            val = score(state) - d
            if val > best_val:
                best_state, best_val = state, val
            zk = state.index(EMPTY)
            for j, kind in self.nbrs[cells[zk]]:
                jk = index_of.get(j)
                if jk is None:
                    continue
                nxt = list(state)
                nxt[zk], nxt[jk] = nxt[jk], EMPTY
                nxt = tuple(nxt)
                nd = d + self.blank_costs[kind]
                if nd < dist.get(nxt, nd+1):
                    dist[nxt] = nd
                    parent[nxt] = state
                    heapq.heappush(heap, (nd, nxt))
        path = []
        state = best_state
        while parent[state] is not None:
            path.append(cells[state.index(EMPTY)])
            state = parent[state]
        for j in reversed(path):
            self.step_blank(j)


def best_prefix(field, costs, moves):
    """Префикс последовательности перемещений с наибольшей F = 100 * P - Σ Cd * Nd (пустой тоже подходит)"""
    rows, cols = field.shape
    pos = [0] * field.size
    placed = 0
    for idx, v in enumerate(field.flatten().tolist()):
        if v != EMPTY:
            pos[v] = idx
            placed += v == idx+1
    offset = {ud.UP_IVAL: -cols, ud.DOWN_IVAL: cols, ud.LEFT_IVAL: -1, ud.RIGHT_IVAL: 1}
    cost_of = {d: int(costs[ud.intdir2costidx[d]]) for d in ud.intdir2costidx}
    cost = 0
    best_val, best_len = ud.TILE_REWARD * placed, 0
    for k, (tile, direction) in enumerate(moves, start=1):
        src = pos[tile]
        dst = src + offset[direction]
        pos[tile] = dst
        placed += (dst == tile-1) - (src == tile-1)
        cost += cost_of[direction]
        val = ud.TILE_REWARD * placed - cost
        if val > best_val:
            best_val, best_len = val, k
    return moves[:best_len]


def solve(field, costs, rounds=True):
    """Возвращает ORDER - список [фишка, направление] с как можно большей целевой функцией.
    rounds=False - без поисков по очереди со сборкой линий (solve_rounds)"""
    rows, cols = field.shape
    if rows == 1 or cols == 1:  # поле-линейка: порядок фишек не меняется, выбираем только место свободной клетки
        variants = []
        for end in (0, field.size-1):
            board = Board(field, costs)
            board.route_blank(end)
            variants.append(best_prefix(field, costs, board.moves))
        return max(variants, key=lambda m: ch.check_order(field, costs, m).target)
    if field.size <= EXACT_MAX_CELLS:   # Дейкстра по всем расположениям: максимум F
        board = Board(field, costs)
        board.solve_final_block(0, 0)
        return board.moves
    _window_results.clear()
    solvable = ch.is_solvable(field)
    most = field.size - (1 if solvable else 2)     # наибольшее P

    def score(moves):
        return ch.check_order(field, costs, moves).target

    if exact_search_fits(rows, cols):
        # точный поиск лучшего решения с P = most (у решаемого поля и с P = most - 1) дешевле быстрого решения.
        # Если он закончен и по расстояниям фишек видно, что с меньшим P лучше не выйти, ответ - оптимум
        quick = _quick_solve(field, costs)
        _report('Точный поиск', True)
        moves, done = exact_search(field, costs, ud.TILE_REWARD * most - score(quick))
        if moves is not None:
            moves = best_prefix(field, costs, moves)
            if score(moves) > score(quick):
                quick = moves
        if done and ud.TILE_REWARD * most - score(quick) <= fewer_tiles_bound(field, costs, most, 2 if solvable else 1):
            return quick
    else:
        quick = []
    best = _solve_general(field, costs)
    if score(quick) > score(best):
        best = quick
    full = ch.check_order(field, costs, best).placed >= most - 1     # полная сборка окупается
    pool = _pool(workers) if workers > 1 and field.size >= PARALLEL_MIN_CELLS else None
    try:
        try:
            found = _solve_candidates(field, costs, full, rounds, pool)
        except Exception:
            if pool is None:
                raise
            # процессы не запустились или прервались (например, программа, вызвавшая решатель, запускает свой код
            # без проверки __name__ == '__main__') - по очереди в этом процессе
            found = _solve_candidates(field, costs, full, rounds, None)
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
    for moves in found:     # из ответов лучший (при равной F - раньше найденный)
        if moves is not None and score(moves) > score(best):
            best = moves
    return best


def _solve_candidates(field, costs, full, rounds, pool):
    """Решения поля способами, кроме сборки и жадной установки (их даёт _solve_general), каждое доведено
    глубокой переоптимизацией (_candidates), по порядку: распутывание, лучевые поиски (у нерешаемого поля -
    ещё и к фишке в углу), поиски «сначала дальние фишки», варианты большого поля (full - полная сборка
    окупается, rounds - с поисками по очереди). pool - процессы, где способы решаются одновременно (ответы те же:
    каждый решается сам по себе); None - по очереди в этом процессе"""
    solvable = ch.is_solvable(field)
    plan = []   # способы по порядку: (заголовок, вид, параметр) для _candidates
    if field.size <= UNWIND_ALWAYS_CELLS or nearly_solved(field):
        plan.append(('Распутывание поля', 'begin', ('unwind', {})))
    if field.size <= BEAM_MAX_CELLS:
        plan.append(('Лучевой поиск', 'begin', ('beam', {})))
        huge = dict(states=BEAM_HUGE_STATES, max_width=BEAM_HUGE_MAX_WIDTH)
        if solvable and field.size >= BEAM_WIDE_MIN_CELLS:
            wide = dict(states=BEAM_WIDE * BEAM_STATES_PER_CELL * field.size)
            plan.append(('Широкий лучевой поиск', 'begin', ('beam', wide)))
        if solvable and field.size >= BEAM_HUGE_MIN_CELLS:
            plan.append(('Очень широкий лучевой поиск', 'begin', ('beam', huge)))
        to = None       # у нерешаемого поля - клетка, к фишке в которой ведут остальные поиски
        if not solvable:
            # поиски к расположениям с фишкой в углу: глубокая переоптимизация (она дольше всего) - у лучших
            defects = defect_cells(field, costs)
            if field.size > BEAM_ALL_DEFECTS_CELLS:
                defects = defects[:BEAM_DEFECTS]
            begun = _run(field, costs, [('Лучевой поиск к фишке в углу', _begin, ('beam', dict(defect=x)))
                                        for x in defects], pool)
            tried = sorted(((m, x) for m, x in zip(begun, defects) if m is not None),
                           key=lambda v: -ch.check_order(field, costs, best_prefix(field, costs, v[0])).target)
            plan += [('Лучевой поиск к фишке в углу: доводка', 'finish', m) for m, _ in tried[:BEAM_DEFECTS_DEEP]]
            if tried:
                to = tried[0][1]
                if field.size >= BEAM_HUGE_MIN_CELLS:
                    plan.append(('Очень широкий лучевой поиск к фишке в углу', 'begin', ('beam', dict(huge, defect=to))))
                if field.size >= BEAM_FAR_MIN_CELLS:
                    plan.append(('Лучевой поиск: сначала дальние фишки', 'far', to))
        elif field.size >= BEAM_FAR_MIN_CELLS:
            plan.append(('Лучевой поиск: сначала дальние фишки', 'far', None))
        if field.size >= BEAM_FAR_HUGE_MIN_CELLS and (solvable or to is not None):
            plan += [('Очень широкий лучевой поиск: сначала дальние фишки', 'begin',
                      ('beam', dict(huge, far=far, pull=pull, even=True, defect=to)))
                     for far, pull in BEAM_FAR_VARIANTS + BEAM_FAR_HUGE_EXTRA]
    if field.size > BEAM_MAX_CELLS and full:
        plan.append(('Сборка краёв, середина - отдельным полем', 'middle', MIDDLE_CELLS))
    if rounds and field.size >= ROUNDS_MIN_CELLS and full:
        runs = list(dict.fromkeys((k, min(start, field.size), 0, False) for k, start in ROUNDS_RUNS))
        for sweep_runs, center in ((ROUNDS_SWEEP_RUNS, False), (ROUNDS_CENTER_RUNS, True)):
            runs += dict.fromkeys((k, min(start, field.size), ROUNDS_SWEEPS, center) for k, start in sweep_runs)
        plan += [('Лучевые поиски по очереди со сборкой линий', 'rounds', run) for run in runs]
    found = _run(field, costs, [(title, _candidates, (kind, param)) for title, kind, param in plan], pool)
    return [moves for variant in found for moves in variant]


def _begin(field, costs, method, kwargs):
    """Начало решения методом method ('unwind' - распутывание, 'beam' - лучевой поиск с параметрами kwargs),
    остаток - обычным решением, переоптимизация в малых окнах; None - метод не сделал ни хода"""
    board = Board(field, costs)
    if method == 'unwind':
        unwind(board)
    else:
        beam(board, **kwargs)
    if not board.moves:
        return None
    rest = np.array(board.cells).reshape(field.shape)
    most = field.size - (1 if ch.is_solvable(field) else 2)
    unfinished = ch.count_placed(rest) < most and mean_shift(rest) > 0
    return polish(field, costs, board.moves + (_solve_general(rest, costs) if unfinished else []))


def _far_beams(field, costs, defect):
    """Поиски с добавками far и pull (BEAM_FAR_VARIANTS) и их цепочки (у нерешаемого поля - к фишке в углу
    клетки defect): остаток каждого - сборкой по линиям, BEAM_FAR_KEEP лучших поисков и лучшая цепочка
    (если она лучше их) доделываются, как в _begin"""
    variants = BEAM_FAR_VARIANTS
    most = field.size - (1 if ch.is_solvable(field) else 2)

    def run(moves, order):
        """Поиски order по очереди от расположения после moves, пока поле не собрано"""
        board = Board(field, costs)
        board.apply_moves(moves)
        for far, pull in order:
            _report('Лучевой поиск: сначала дальние фишки', True)
            beam(board, defect=defect, far=far, pull=pull, even=True)
            rest = np.array(board.cells).reshape(field.shape)
            if ch.count_placed(rest) >= most:
                return board.moves, rest, False
        return board.moves, rest, mean_shift(rest) > 0

    def screen(moves, rest, unfinished):
        """F, если остаток быстро доделать сборкой по линиям"""
        tail = construct(rest, costs, True) if unfinished else []
        return ch.check_order(field, costs, best_prefix(field, costs, polish(field, costs, moves + tail))).target

    singles = [run([], [v]) for v in variants]
    quick = [screen(*v) if v[0] else None for v in singles]
    ranked = sorted((k for k in range(len(variants)) if singles[k][0]), key=lambda k: (-quick[k], k))
    if not ranked:
        return []
    chosen = [singles[k] for k in ranked[:BEAM_FAR_KEEP]]
    # цепочки: где поиск застрял, продолжают остальные варианты по очереди - от первого, от последнего
    # и от лучшего поиска (на 12 x 12 - 20 x 20 ещё до +100-900 F; второй и третий круг ничего не дали)
    chains, starts = [], []
    for k, order in ((0, variants[1:] + variants[:1]), (len(variants)-1, variants[-2::-1] + variants[-1:]),
                     (ranked[0], [v for j, v in enumerate(variants) if j != ranked[0]] + [variants[ranked[0]]])):
        if singles[k][2] and (k, order) not in starts:
            starts.append((k, order))
            chain = run(singles[k][0], order)
            if len(chain[0]) > len(singles[k][0]):
                chains.append((screen(*chain), len(chains), chain))
    best_chain = max(chains, key=lambda v: (v[0], -v[1]), default=None)
    if best_chain and best_chain[0] > quick[ranked[0]]:
        chosen.append(best_chain[2])
    return [polish(field, costs, moves + (_solve_general(rest, costs) if unfinished else []))
            for moves, rest, unfinished in chosen]


def _candidates(field, costs, kind, param):
    """Решения поля одним способом (список; None - решения нет), каждое доведено глубокой переоптимизацией
    и обрезано до лучшего префикса: 'begin' - начало методом, остаток - обычным решением (param - метод
    и параметры для _begin); 'finish' - param - уже найденное решение; 'far' - поиски «сначала дальние фишки»
    (param - клетка для фишки в углу или None, _far_beams); 'middle', 'rounds' - вариант большого поля
    (_big_variant)"""
    if kind == 'begin':
        found = [_begin(field, costs, *param)]
    elif kind == 'finish':
        found = [param]
    elif kind == 'far':
        found = _far_beams(field, costs, param)
    else:
        found = _big_variant(kind, field, costs, param)
    done = []
    for moves in found:
        if moves is not None:
            _report('Переоптимизация ходов', True)
            moves = best_prefix(field, costs, deep_polish(field, costs, moves))
        done.append(moves)
    return done


def _solve_general(field, costs):
    """Решение поля не меньше 2 x 2 и больше EXACT_MAX_CELLS клеток: варианты сборки и жадной установки"""
    # варианты: полная сборка (лучший префикс), жадная установка выгодных фишек,
    # и жадная установка после лучшего префикса полной сборки. Жадная установка - либо сразу без учёта
    # подвода свободной клетки, либо сначала с учётом, потом без (дальние группы фишек - в конце).
    # С нуля она пропускается, если сборка уже дала больше, чем сумма выгод всех фишек по отдельности
    # (жадная установка получает не больше ~80% этой суммы), а после сборки - если та поставила все фишки
    count = len(CONSTRUCT_VARIANTS) if field.size <= PORTFOLIO_MAX_CELLS else 1
    lower, gain = full_solve_bounds(field, costs)
    if field.size > SKIP_HOPELESS_MIN_CELLS and lower >= gain:
        count = 0
        _report(f'Полная сборка пропущена (стоит от {lower:_}, даёт {gain:_})'.replace('_', ' '), True)
    built = []  # (F, номер варианта, лучший префикс переоптимизированной сборки)
    for away, col_first in CONSTRUCT_VARIANTS[:count]:
        _report('Сборка поля по линиям' + (f' (вариант {len(built)+1} из {count})' if count > 1 else ''), True)
        moves = construct(field, costs, True, away, col_first)
        _report('Переоптимизация ходов сборки', True)
        moves = best_prefix(field, costs, polish(field, costs, moves))
        built.append((ch.check_order(field, costs, moves).target, len(built), moves))
    ranked = sorted(built, key=lambda v: (-v[0], v[1]))
    prefix = ranked[0][2] if ranked else []
    result = ch.check_order(field, costs, prefix)
    starts = []
    if not prefix or result.target < Board(field, costs).single_tiles_bound():
        starts.append([])
    if prefix and result.placed < field.size - 1:
        starts.append(prefix)
    variants = [prefix]
    for start in starts:
        for passes in ((True, False), (False,)):
            _report(f'Жадная установка фишек (вариант {len(variants)} из {2*len(starts)})', True)
            board = Board(field, costs)
            board.apply_moves(start)
            for pay_travel in passes:
                board.place_cheap_tiles(pay_travel)
            variants.append(best_prefix(field, costs, board.moves))
    best = max(variants, key=lambda m: ch.check_order(field, costs, m).target)
    if best is not prefix:  # префиксы сборки уже переоптимизированы
        _report('Переоптимизация ходов', True)
        candidates = [polish(field, costs, best)]
    elif built and len(prefix) <= DEEP_POLISH_HEAVY_MOVES:
        chosen = sorted({v[1] for v in ranked[:PORTFOLIO_DEEP]} | {0})
        candidates = [built[k][2] for k in chosen]
    else:
        candidates = [prefix]
    # короткие решения доводятся и с оценкой по конфликтам в линиях, и без неё: поиски идут разными путями,
    # и то один, то другой вариант дешевле (на 54 полях 4 x 4 с конфликтами - на 12, без них - на 2).
    # Из двух берётся лучший, так что ответ не хуже, чем был до появления этой оценки (97e5226)
    finals = []
    for m in candidates:
        for conflicts in (True, False) if len(m) <= DEEP_POLISH_HEAVY_MOVES else (True,):
            _report('Глубокая переоптимизация ходов', True)
            finals.append(best_prefix(field, costs, deep_polish(field, costs, m, conflicts)))
    return max(finals, key=lambda m: ch.check_order(field, costs, m).target)


def solve_middle(field, costs, stop_cells):
    """Края поля - сборкой по линиям, пока не собранная область (правый нижний угол) не станет не больше
    stop_cells клеток, а она решается как отдельное поле (solve): на поле до BEAM_MAX_CELLS клеток там есть
    лучевые поиски, которым большое поле не по силам. Поиски по очереди со сборкой линий (solve_rounds) там не
    нужны: они есть для всего поля. Ходы - в номерах фишек всего поля"""
    board, r0, c0 = _construct_board(field, costs, stop_cells=stop_cells)
    sub, tiles = _region(board, r0, c0)
    return board.moves + [[tiles[t], d] for t, d in solve(sub, costs, rounds=False)]


def solve_rounds(field, costs, start_cells=ROUNDS_CELLS, scale=1, sweeps=0, windows=(), center=False):
    """Края поля - сборкой по линиям, пока не собранная область не станет не больше start_cells клеток,
    дальше по очереди: лучевые поиски по области (ROUNDS_VARIANTS, как по отдельному полю), где они застряли -
    одна линия сборкой, и снова поиски в оставшейся области. Поиски на большой области застревают быстро:
    свободная клетка уходит в угол, где все соседние фишки хотят от неё уйти; на области до 20 x 20 - 25 x 25
    они часто собирают её почти целиком, а после каждой линии область меньше и поиск снова идёт дальше.
    scale - во сколько раз луч шире обычного (и число расположений, и наибольшая ширина).
    sweeps - сколько раз в области возвращать свободную клетку и снова пускать поиски, прежде чем собирать
    линию (ROUNDS_SWEEP_RATIO); 0 - сразу линия. center - возвращать её к клетке с фишкой не на месте, ближайшей
    к центру таких клеток (_sweep_target), иначе - к первой такой клетке.
    windows - решения с окнами: пары (наибольшее число линий окна, как решать окно - level для _window_moves).
    На поздней стадии беспорядок у края области, где будет следующая линия, решается отдельным полем
    (_edge_window) с первой области, где это получается, и до конца. Если windows не пусто, возвращается список:
    ходы и решение с окнами (или None) для каждой пары из windows"""
    most = field.size - (1 if ch.is_solvable(field) else 2)
    fails = 0   # области подряд, где возврат свободной клетки не окупился
    alts = [None] * len(windows)    # решения с окнами (ходы), когда они посчитаны
    now = None                      # сейчас идёт решение с окнами: (линий, level); None - обычное

    def search(board, r0, c0):
        """Поиски по области, True - все фишки, какие можно, на местах"""
        nonlocal fails, now
        sub, tiles = _region(board, r0, c0)
        region = Board(sub, costs)

        def beams():
            for far, pull in ROUNDS_VARIANTS:
                beam(region, states=scale * BEAM_STATES_PER_CELL * region.size, far=far, pull=pull, even=True,
                     max_width=scale * ROUNDS_MAX_WIDTH)

        beams()
        if sweeps and fails < ROUNDS_SWEEP_GIVE_UP:
            # путь свободной клетки назад выбирается так же, как при сборке: сдвигая фишки к их местам
            region.away = [max(2, AWAY_OTHER * min(region.step_lb_v, region.step_lb_h))] * region.size
            kept = 0
            for _ in range(sweeps):
                target = _sweep_target(region, center)
                if target is None:
                    break
                snap = region._snapshot()
                before = region.route_distance()
                region.route_blank(target)
                beams()
                gain = before - region.route_distance()
                if gain <= 0 or region._cost_since(snap) > ROUNDS_SWEEP_RATIO * gain:
                    region._restore(snap)
                    break
                region.barrier = snap[2]
                kept += 1
            fails = 0 if kept else fails + 1
        if now and _edge_window(region, costs, scale, sub.shape[0] >= sub.shape[1], *now):
            beams()
        board.apply_moves([[tiles[t], d] for t, d in region.moves])
        done = ch.count_placed(np.array(board.cells).reshape(field.shape)) >= most
        for i, mode in enumerate(windows):
            if alts[i] is not None or now or done:
                continue
            # решение с окнами с этой области до конца; поле затем возвращается, и решение идёт как обычно
            snap, away, kept_fails = board._snapshot(), board.away[:], fails
            sub, tiles = _region(board, r0, c0)
            region = Board(sub, costs)
            if _edge_window(region, costs, scale, sub.shape[0] >= sub.shape[1], *mode):
                now = mode
                beams()
                board.apply_moves([[tiles[t], d] for t, d in region.moves])
                if ch.count_placed(np.array(board.cells).reshape(field.shape)) < most:
                    _construct_lines(board, r0, c0, between=search, between_cells=start_cells, skip_between=True)
                alts[i] = board.moves[:]
                now = None
            board._restore(snap)
            board.away, fails = away, kept_fails
        return done

    moves = _construct_board(field, costs, between=search, between_cells=start_cells)[0].moves
    return [moves] + alts if windows else moves


def _sweep_target(region, center):
    """Куда возвращать свободную клетку в области (solve_rounds): первая клетка с фишкой не на месте или, если center,
    та из таких клеток, что ближе всех к их центру (среднему по строкам и столбцам); None - все фишки на местах"""
    cols = region.cols
    wrong = [i for i, t in enumerate(region.cells) if t != EMPTY and t != i+1]
    if not wrong or not center:
        return wrong[0] if wrong else None
    r, c = sum(i // cols for i in wrong) / len(wrong), sum(i % cols for i in wrong) / len(wrong)
    return min(wrong, key=lambda i: abs(i // cols - r) + abs(i % cols - c))


def _edge_window(region, costs, scale, row_next, lines=ROUNDS_WINDOW_LINES, level=0):
    """Поздняя стадия поисков по очереди: беспорядок у края области, где будет следующая линия (верхний ряд,
    если row_next, иначе левый столбец), решается отдельным полем - окном из k <= lines линий у этого края. Сборка линии тянет фишки из соседней линии, и беспорядок переходит в неё, так от линии
    к линии до конца (на 40 x 40 - по 100-180 ходов на ряд). Окно берётся замкнутым (фишки его мест - в нём)
    и решаемым; свободная клетка снаружи идёт в клетку под правым нижним углом окна (у столбцов - справа от него),
    входит в угол, окно решается как поле с ней в углу (_window_moves с этим level), и она выходит обратно.
    True - окно решено (ходы сделаны в region)"""
    R, C = region.rows, region.cols
    if all(region.cells[q] == q + 1 for q in (range(C) if row_next else range(0, R * C, C))):
        return False
    for k in range(2, lines + 1):
        if row_next:
            h, w, e, o = k, C, (k-1)*C + C-1, k*C + C-1
        else:
            h, w, e, o = R, k, (R-1)*C + k-1, (R-1)*C + k
        if h >= R - 1 and w >= C - 1:
            return False
        cells = [r*C + c for r in range(h) for c in range(w)]
        inside = set(cells)
        if region.blank in inside or region.cells[e] != e + 1 or any(region.cells[q] - 1 not in inside for q in cells):
            continue
        local = {q: i for i, q in enumerate(cells)}
        sub = np.array([EMPTY if q == e else local[region.cells[q] - 1] + 1 for q in cells]).reshape(h, w)
        if ch.is_solvable(sub):
            break
    else:
        return False
    snap = region._snapshot()
    for q in cells:
        region.locked[q] = 1
    try:
        region.route_blank(o)
    except RuntimeError:
        region._restore(snap)
        return False
    for q in cells:
        region.locked[q] = 0
    region.step_blank(e)
    moves = _window_moves(sub, costs, scale, level)
    if moves is None:
        region._restore(snap)
        return False
    region.apply_moves([[cells[t-1] + 1, d] for t, d in moves])
    region.step_blank(o)
    region.barrier = snap[2]
    return True


def _window_moves(field, costs, scale, level=0):
    """Ходы, собирающие окно (_edge_window) целиком: дешевле из быстрого решения (_quick_solve) и поисков
    ROUNDS_VARIANTS по окну с доборкой сборкой; None - не собрали. level 1 - решения доводятся глубокой
    переоптимизацией: у решения окна (сотни ходов) она делает больше проходов, чем у решения всего поля;
    level 2 - окно от ROUNDS_WINDOW_ROUNDS_CELLS клеток решается ещё и поисками по очереди (обычными и с окнами)"""
    board = Board(field, costs)
    for far, pull in ROUNDS_VARIANTS:
        beam(board, states=scale * BEAM_STATES_PER_CELL * board.size, far=far, pull=pull, even=True,
             max_width=scale * ROUNDS_MAX_WIDTH)
    found = [_quick_solve(field, costs),
             polish(field, costs, board.moves + construct(np.array(board.cells).reshape(field.shape), costs))]
    if level == 2 and field.size >= ROUNDS_WINDOW_ROUNDS_CELLS:
        found += [polish(field, costs, m) for m in solve_rounds(field, costs, field.size, ROUNDS_WINDOW_SCALE, 0,
                                                              ((ROUNDS_WINDOW_LINES, 0),)) if m is not None]
    if level:
        found = [deep_polish(field, costs, m) for m in found]
    found = [(ch.check_order(field, costs, m), m) for m in found]
    found = [(res.cost, m) for res, m in found if res.placed == field.size - 1]
    return min(found, key=lambda v: v[0])[1] if found else None


def _big_variant(kind, field, costs, param):
    """Решения большого поля одним вариантом с переоптимизацией в малых окнах (список): 'middle' - края сборкой
    по линиям, область до param клеток - отдельным полем (solve_middle); 'rounds' - поиски по очереди
    со сборкой линий, param = (во сколько раз луч шире обычного, с области скольких клеток начинать поиски,
    сколько раз возвращать свободную клетку, возвращать ли её к центру беспорядка) (solve_rounds), и решения
    с окнами на поздней стадии (ROUNDS_WINDOWS), если были"""
    if kind == 'middle':
        found = [solve_middle(field, costs, param)]
    else:
        scale, start, sweeps, center = param
        found = [m for m in solve_rounds(field, costs, start, scale, sweeps, ROUNDS_WINDOWS, center) if m is not None]
    return [polish(field, costs, moves) for moves in found]


def _quiet():
    """Начало процесса для способов решения: без вывода хода решения (его ведёт основной процесс)
    и без своих процессов"""
    global progress, workers
    progress, workers = None, 1


def _pool(n):
    """n процессов для способов решения (_run). spawn - новый процесс Python, как в Windows, на всех системах
    одинаково"""
    return ProcessPoolExecutor(n, multiprocessing.get_context('spawn'), initializer=_quiet)


def worker_count():
    """Сколько процессов для способов решения: по числу ядер процессора, но не больше, чем помещается в доступную
    память (WORKER_MEMORY на процесс); если память не узнать - по числу ядер"""
    count = os.cpu_count() or 1
    memory = _available_memory()
    return count if memory is None else max(1, min(count, memory // WORKER_MEMORY))


def _available_memory():
    """Доступная память в байтах: в Linux - MemAvailable, в Windows - свободная физическая память, в других
    системах - вся физическая память; None - узнать не удалось"""
    try:
        with open('/proc/meminfo', encoding='ascii') as meminfo:
            for line in meminfo:
                if line.startswith('MemAvailable:'):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    try:
        if sys.platform == 'win32':
            import ctypes

            class MemoryStatus(ctypes.Structure):      # MEMORYSTATUSEX
                _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
                    (name, ctypes.c_ulonglong) for name in ('total', 'available', 'total_page', 'available_page',
                                                            'total_virtual', 'available_virtual', 'extended')]

            status = MemoryStatus(length=ctypes.sizeof(MemoryStatus))
            return status.available if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) else None
        return os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')
    except Exception:   # нет такого вызова в этой системе
        return None


def _run(field, costs, tasks, pool=None):
    """Результаты задач tasks (заголовок, функция, параметры: функция(field, costs, *параметры)) в том же порядке:
    одновременно в процессах pool или, если pool нет, по очереди в этом процессе"""
    if pool is None:
        results = []
        for title, func, args in tasks:
            _report(title, True)
            results.append(func(field, costs, *args))
        return results
    # задачи в конце списка дольше: они начинаются первыми, чтобы в конце не ждать одной из них
    futures = [pool.submit(func, field, costs, *args) for _, func, args in tasks[::-1]][::-1]
    _report(f'Способы решения одновременно ({len(futures)})', True)
    for done, _ in enumerate(as_completed(futures), 1):
        _report(f'готово {done} из {len(futures)}')
    return [f.result() for f in futures]


def _region(board, r0, c0):
    """Не собранная область поля (правый нижний угол от клетки r0, c0) как отдельное поле и номера фишек:
    номер в области -> номер на поле"""
    rows, cols = board.rows, board.cols
    h, w = rows - r0, cols - c0
    sub = np.full((h, w), EMPTY)
    tiles = {}
    for i in range(h):
        for j in range(w):
            t = board.cells[(r0+i)*cols + c0+j]
            if t != EMPTY:
                k = ((t-1) // cols - r0) * w + (t-1) % cols - c0 + 1
                sub[i, j] = k
                tiles[k] = t
    return sub, tiles


def _quick_solve(field, costs):
    """Быстрое решение малого поля (без переоптимизации в больших окнах): сборка по линиям, жадные установки
    и лучевой поиск (у нерешаемого поля - к трём расположениям с фишкой в углу), остаток - сборкой"""
    rows, cols = field.shape
    variants = [best_prefix(field, costs, polish(field, costs, construct(field, costs, True)))]
    for passes in ((True, False), (False,)):
        board = Board(field, costs)
        for pay_travel in passes:
            board.place_cheap_tiles(pay_travel)
        variants.append(best_prefix(field, costs, board.moves))
    searches = [beam] if ch.is_solvable(field) else [partial(beam, defect=x) for x in defect_cells(field, costs)[:3]]
    for method in searches:
        board = Board(field, costs)
        method(board)
        rest = construct(np.array(board.cells).reshape(rows, cols), costs, True)
        variants.append(best_prefix(field, costs, polish(field, costs, board.moves + rest)))
    return max(variants, key=lambda m: ch.check_order(field, costs, m).target)


def _weighted_distance(a, b, cols, costs):
    """Нижняя оценка стоимости пути фишки из клетки a в клетку b: число шагов по каждому направлению
    на его цену (costs - U D L R)"""
    dr, dc = b // cols - a // cols, b % cols - a % cols
    return (dr * costs[1] if dr > 0 else -dr * costs[0]) + (dc * costs[3] if dc > 0 else -dc * costs[2])


def fewer_tiles_bound(field, costs, most, skip):
    """Нижняя оценка «цены» (стоимость + 100 * (most - P)) решений с P <= most - skip: каждая фишка, которая
    не на месте и будет поставлена, пройдёт хотя бы своё расстояние (_weighted_distance), так что
    поставить P фишек - не дешевле суммы самых малых из этих расстояний"""
    cols = field.shape[1]
    costs = [int(c) for c in costs]
    cells = field.flatten().tolist()
    dists = sorted(_weighted_distance(i, v-1, cols, costs) for i, v in enumerate(cells) if v != EMPTY and v != i+1)
    placed = ch.count_placed(field)
    bound = None
    for k in range(skip, most - placed + 1):
        v = ud.TILE_REWARD * k + sum(dists[:most - k - placed])
        bound = v if bound is None or v < bound else bound
    return float('inf') if bound is None else bound


def defect_cells(field, costs):
    """Для нерешаемого поля: клетки, фишка которых может остаться в правом нижнем углу при P = N*M - 2
    (свободная клетка тогда стоит на её месте, от угла до клетки чётное число шагов). По возрастанию того,
    насколько путь фишки в угол дороже её пути на своё место (с ценами ходов)"""
    rows, cols = field.shape
    n = field.size
    cost_of = {d: int(costs[ud.intdir2costidx[d]]) for d in ud.intdir2costidx}

    def wdist(a, b):
        dr, dc = b // cols - a // cols, b % cols - a % cols
        return ((dr * cost_of[ud.DOWN_IVAL] if dr > 0 else -dr * cost_of[ud.UP_IVAL]) +
                (dc * cost_of[ud.RIGHT_IVAL] if dc > 0 else -dc * cost_of[ud.LEFT_IVAL]))

    pos = {v: i for i, v in enumerate(field.ravel().tolist())}
    cells = [x for x in range(n-1) if (rows-1 - x // cols + cols-1 - x % cols) % 2 == 0]
    return sorted(cells, key=lambda x: (wdist(pos[x+1], n-1) - wdist(pos[x+1], x), x))


def full_solve_bounds(field, costs):
    """Нижняя оценка стоимости полной сборки - каждая фишка проходит хотя бы расстояние до своего места
    (сумма манхэттенских расстояний с ценами ходов по направлениям), и сколько она даёт: 100 за каждую
    фишку не на месте"""
    rows, cols = field.shape
    flat = field.ravel()
    cells = np.flatnonzero(flat != EMPTY)
    goals = flat[cells] - 1     # фишка k должна стоять в клетке k-1
    dr, dc = goals // cols - cells // cols, goals % cols - cells % cols
    cost_of = {d: int(costs[ud.intdir2costidx[d]]) for d in ud.intdir2costidx}
    lower = (np.where(dr > 0, dr * cost_of[ud.DOWN_IVAL], -dr * cost_of[ud.UP_IVAL]).sum() +
             np.where(dc > 0, dc * cost_of[ud.RIGHT_IVAL], -dc * cost_of[ud.LEFT_IVAL]).sum())
    return int(lower), ud.TILE_REWARD * int(np.count_nonzero(goals != cells))


def mean_shift(field):
    """На сколько клеток в среднем фишки смещены от своих мест (по строкам + по столбцам)"""
    cols = field.shape[1]
    flat = field.ravel()
    cells = np.flatnonzero(flat != EMPTY)
    goals = flat[cells] - 1
    return float((np.abs(goals // cols - cells // cols) + np.abs(goals % cols - cells % cols)).mean())


def nearly_solved(field):
    """Почти собранное ли поле, то есть стоит ли его распутывать (unwind): фишки смещены от мест в среднем
    не больше чем на UNWIND_MAX_SHIFT клеток и не больше доли UNWIND_REL_SHIFT от смещения у случайного поля
    того же размера (в среднем (n - 1/n) / 3 по строкам плюс то же по столбцам)"""
    rows, cols = field.shape
    random_shift = (rows - 1/rows + cols - 1/cols) / 3
    return mean_shift(field) <= min(UNWIND_MAX_SHIFT, UNWIND_REL_SHIFT * random_shift)


def unwind(board):
    """Распутывание поля: свободная клетка ведётся так, чтобы фишки шли к своим местам. Если поле перемешано
    ходами от собранного, смещённые фишки лежат вдоль следа свободной клетки, и дешевле всего вести её назад
    по следу, возвращая фишки на места по одной (сборка по линиям тратит на фишку, смещённую на 1-2 клетки,
    5-9 ходов). На случайном поле так же сначала дёшево сокращаются расстояния фишек до мест (около 2 ходов
    на клетку расстояния против 2,5 у сборки по линиям). Путь неизвестен, поэтому повторяется: ограниченный A*
    от текущего поля (не больше UNWIND_NODES состояний) по оценке «взвешенные расстояния фишек до мест +
    штраф за пары фишек своей линии в обратном порядке», из пути к узлу с наименьшей оценкой выполняется доля
    UNWIND_COMMIT. Штраф нужен, чтобы не оставлять позади переставленные пары: оценка у них мала, а исправлять
    их долго. Останавливается, когда поиск не находит, как уменьшить оценку: остаются разрозненные перестановки
    или запутанные участки (на больших случайных полях свободная клетка упирается в край), их доделывает
    обычное решение. Ходы добавляются в board"""
    cells, cols = board.cells, board.cols
    row_of, col_of, nbrs = board.row_of, board.col_of, board.nbrs
    rc = board.route_cost
    c_up, c_down, c_left, c_right = (rc[d] for d in (ud.UP_IVAL, ud.DOWN_IVAL, ud.LEFT_IVAL, ud.RIGHT_IVAL))
    step_cost = board.blank_costs
    v_pen, h_pen = UNWIND_CONFLICT * (c_up + c_down), UNWIND_CONFLICT * (c_left + c_right)
    mask = (1 << 64) - 1
    salt = [(q * 0x9E3779B97F4A7C15 + 0x632BE59BD9B4E019) & mask for q in range(board.size)]

    def key(q, t):  # вклад «фишка t в клетке q» в хеш расположения
        return ((salt[q] ^ (t + 2)) * 0xBF58476D1CE4E5B9) & mask

    def dist(t, q):
        g = t - 1
        dr, dc = row_of[g] - row_of[q], col_of[g] - col_of[q]
        return (dr*c_down if dr > 0 else -dr*c_up) + (dc*c_right if dc > 0 else -dc*c_left)

    def row_pairs(t, q):    # фишки строки клетки q, чьё место в этой строке, в обратном порядке с t в q
        r, c, gc = row_of[q], col_of[q], col_of[t-1]
        n = 0
        for x, u in enumerate(cells[r*cols:(r+1)*cols]):
            if x != c and u != EMPTY and row_of[u-1] == r and (x < c) != (col_of[u-1] < gc):
                n += 1
        return n

    def col_pairs(t, q):
        r, c, gr = row_of[q], col_of[q], row_of[t-1]
        n = 0
        for y, u in enumerate(cells[c::cols]):
            if y != r and u != EMPTY and col_of[u-1] == c and (y < r) != (row_of[u-1] < gr):
                n += 1
        return n

    def delta(t, j, z):     # изменение оценки: фишка t едет из клетки j в свободную клетку z
        dh = dist(t, z) - dist(t, j)
        g = t - 1
        if row_of[j] != row_of[z]:  # ход по вертикали: t входит в свою строку или выходит из неё
            if row_of[g] == row_of[z]:
                dh += v_pen * row_pairs(t, z)
            elif row_of[g] == row_of[j]:
                dh -= v_pen * row_pairs(t, j)
        elif col_of[g] == col_of[z]:
            dh += h_pen * col_pairs(t, z)
        elif col_of[g] == col_of[j]:
            dh -= h_pen * col_pairs(t, j)
        return dh

    h_root = v_pairs = h_pairs = 0
    for q, t in enumerate(cells):
        if t != EMPTY:
            h_root += dist(t, q)
            if row_of[t-1] == row_of[q]:
                v_pairs += row_pairs(t, q)
            if col_of[t-1] == col_of[q]:
                h_pairs += col_pairs(t, q)
    h_root += v_pen * v_pairs // 2 + h_pen * h_pairs // 2    # каждая пара посчитана от обеих фишек
    h_start = h_root
    # выполняется только начало пути, и оценка после него может вырасти, поэтому расположение может
    # повториться (так бывает при нулевой цене хода). Следующий шаг зависит только от расположения, так что
    # после повтора распутывание пошло бы по кругу - оно останавливается
    state, visited = 0, set()
    while h_root > 0:
        for limit in (UNWIND_NODES, 4*UNWIND_NODES):
            best, par, blank_at, gs, hs = _unwind_search(board, h_root, limit, delta, key, step_cost)
            if hs[best] < h_root:
                break
        else:
            break   # оценку не уменьшить: остаток доделывает обычное решение
        path = []
        while best > 0:
            path.append(blank_at[best])
            best = par[best]
        path.reverse()
        for j in path[:max(1, int(len(path) * UNWIND_COMMIT))]:
            z, t = board.blank, cells[j]
            h_root += delta(t, j, z)
            state ^= key(j, t) ^ key(z, t) ^ key(z, EMPTY) ^ key(j, EMPTY)
            board.step_blank(j)
        if state in visited:
            break
        visited.add(state)
        _report(f'оценка {h_root // COST_SCALE} из {h_start // COST_SCALE}, ходов {len(board.moves)}')


def _unwind_search(board, h_root, limit, delta, key, step_cost):
    """Поиск распутывания (unwind): A* от текущего поля board, не больше limit раскрытых состояний.
    Возвращает лучший узел (с наименьшей оценкой, из равных - с наименьшей стоимостью пути) и массивы узлов:
    родитель, клетка свободной, стоимость пути, оценка"""
    cells, nbrs = board.cells, board.nbrs
    root = board.blank
    # узлы поиска: родитель, клетка свободной, g, оценка, хеш (относительно корня)
    par, blank_at, gs, hs, keys = [-1], [root], [0], [h_root], [0]
    heap = [(h_root, h_root, 0)]
    seen = {0: 0}
    best = expanded = 0
    while heap and expanded < limit:
        _, h, k = heapq.heappop(heap)
        g = gs[k]
        if seen[keys[k]] < g:
            continue
        expanded += 1
        path = []   # поле узла: ходы от корня выполняются и потом отменяются
        node = k
        while node > 0:
            path.append(blank_at[node])
            node = par[node]
        z = root
        for j in reversed(path):
            cells[z], cells[j] = cells[j], EMPTY
            z = j
        back = blank_at[par[k]] if k else -1
        for j, kind in nbrs[z]:
            if j == back:
                continue
            t = cells[j]
            nh = h + delta(t, j, z)
            ng = g + step_cost[kind]
            nk = keys[k] ^ key(j, t) ^ key(z, t) ^ key(z, EMPTY) ^ key(j, EMPTY)
            if seen.get(nk, ng + 1) <= ng:
                continue
            seen[nk] = ng
            par.append(k)
            blank_at.append(j)
            gs.append(ng)
            hs.append(nh)
            keys.append(nk)
            heapq.heappush(heap, (ng + nh, nh, len(par) - 1))
            if nh < hs[best] or nh == hs[best] and ng < gs[best]:
                best = len(par) - 1
        for j in path[1:]:      # отмена: свободная клетка возвращается к корню
            cells[z], cells[j] = cells[j], EMPTY
            z = j
        if path:
            cells[z], cells[root] = cells[root], EMPTY
    return best, par, blank_at, gs, hs


class _CodeSet:
    """Множество хешей расположений для лучевого поиска (64 бита, 0 не бывает): открытая адресация. Хеши
    расположений распределены неравномерно (и старшие, и младшие биты), поэтому в таблице хранится хеш
    с перемешанными битами (перемешивание обратимое, как в MurmurHash3), а место в таблице - его старшие
    биты. Хеши ищутся и добавляются сразу пачками, массивами numpy. Размер таблицы - с запасом под expected
    хешей (заполнено не больше 60%), чтобы не перестраивать её по ходу поиска.
    Таблица (на больших полях - до 2 ГБ) переходит от поиска к поиску: после поиска (release) записанные места
    снова нули, и таблицу берёт следующее множество, если она не меньше нужной. Новую память система отдаёт
    по страницам (4 КБ) при первой записи в каждую, и это дорого: короткий поиск на поле 30 x 30 тратил на это
    до 90% времени"""
    LOAD = 0.6
    CLEAR_ALL = 16      # записей больше 1/16 таблицы - после поиска обнуляется вся таблица, иначе - только они
    spare = None        # обнулённая таблица прошлого поиска

    def __init__(self, expected):
        self.bits = 16
        while (1 << self.bits) * self.LOAD < expected:
            self.bits += 1
        table, _CodeSet.spare = _CodeSet.spare, None
        if table is None or len(table) < 1 << self.bits:
            table = None
            table = np.zeros(1 << self.bits, np.uint64)
        self.table, self.bits = table, len(table).bit_length() - 1
        self.count = 0
        self.written, self.marks = [], 0      # места записей, пока их не больше len(table) / CLEAR_ALL

    def release(self):
        """Множество больше не нужно: таблица, снова из нулей, - следующему"""
        if self.written is None:
            self.table.fill(0)
        elif self.written:
            self.table[np.concatenate(self.written)] = 0
        _CodeSet.spare, self.table = self.table, None

    @staticmethod
    def _mix(codes):
        k = codes ^ (codes >> np.uint64(33))
        k *= np.uint64(0xFF51AFD7ED558CCD)
        k ^= k >> np.uint64(33)
        k *= np.uint64(0xC4CEB9FE1A85EC53)
        return k ^ (k >> np.uint64(33))

    def contains(self, codes):
        """Для каждого хеша из codes - есть ли он в множестве"""
        keys = self._mix(codes)
        table = self.table
        mask = len(table) - 1
        idx = (keys >> np.uint64(64 - self.bits)).astype(np.int64)
        res = np.zeros(len(keys), bool)
        act = np.arange(len(keys))
        while len(act):
            t = table[idx[act]]
            hit = t == keys[act]
            res[act[hit]] = True
            act = act[~hit & (t != 0)]      # на месте другой хеш - дальше, до пустого места
            idx[act] = (idx[act] + 1) & mask
        return res

    def add(self, codes):
        """Добавление разных хешей, которых в множестве нет; если места мало - таблица вдвое больше"""
        if self.count + len(codes) > len(self.table) * self.LOAD:
            old = self.table[self.table != 0]
            while (1 << self.bits) * self.LOAD < self.count + len(codes):
                self.bits += 1
            self.table = None
            self.table = np.zeros(1 << self.bits, np.uint64)
            self.written, self.marks = [], 0
            self._put(old)
        self._put(self._mix(codes))
        self.count += len(codes)

    def _put(self, keys):
        table = self.table
        mask = len(table) - 1
        idx = (keys >> np.uint64(64 - self.bits)).astype(np.int64)
        act = np.arange(len(keys))
        while len(act):
            free = table[idx[act]] == 0
            f = act[free]
            pos = idx[f]
            table[pos] = keys[f]            # из нескольких хешей на одно место записывается один
            if self.written is not None:
                self.marks += len(pos)
                if self.marks * self.CLEAR_ALL > len(table):
                    self.written = None
                else:
                    self.written.append(pos)
            placed = np.zeros(len(act), bool)
            placed[free] = table[pos] == keys[f]
            act = act[~placed]
            idx[act] = (idx[act] + 1) & mask


class _LineMemo:
    """Запомненные ответы _out_of_line (сколько своих фишек выйдут из линии) по хешам линий: открытая
    адресация, пачками, как в _CodeSet. Хеш 0 (в линии нет своих фишек) находится всегда, с ответом 0:
    пустое место таблицы - тоже 0"""

    def __init__(self):
        self.bits, self.count = 12, 0
        self.keys = np.zeros(1 << self.bits, np.uint64)
        self.vals = np.zeros(1 << self.bits, np.int8)

    def _find(self, keys):
        """Место каждого ключа в таблице: там он сам или пусто"""
        table, mask = self.keys, len(self.keys) - 1
        idx = (keys >> np.uint64(64 - self.bits)).astype(np.int64)
        act = np.arange(len(keys))
        while len(act):
            t = table[idx[act]]
            act = act[(t != keys[act]) & (t != 0)]
            idx[act] = (idx[act] + 1) & mask
        return idx

    def get(self, codes):
        """Запомненные ответы для хешей codes и какие из них есть"""
        keys = _CodeSet._mix(codes)
        idx = self._find(keys)
        return self.vals[idx].astype(np.int64), self.keys[idx] == keys

    def put(self, codes, vals):
        """Запомнить ответы vals для разных хешей codes, которых нет (заполнено не больше половины таблицы)"""
        if (self.count + len(codes)) * 2 > len(self.keys):
            full = self.keys != 0
            old_keys, old_vals = self.keys[full], self.vals[full]
            while (self.count + len(codes)) * 2 > 1 << self.bits:
                self.bits += 1
            self.keys = np.zeros(1 << self.bits, np.uint64)
            self.vals = np.zeros(1 << self.bits, np.int8)
            self._place(old_keys, old_vals)
        self._place(_CodeSet._mix(codes), np.asarray(vals, np.int8))
        self.count += len(codes)

    def _place(self, keys, vals):
        table, mask = self.keys, len(self.keys) - 1
        idx = (keys >> np.uint64(64 - self.bits)).astype(np.int64)
        act = np.arange(len(keys))
        while len(act):
            free = table[idx[act]] == 0
            f = act[free]
            pos = idx[f]
            table[pos] = keys[f]            # из нескольких ключей на одно место записывается один
            placed = np.zeros(len(act), bool)
            placed[free] = table[pos] == keys[f]
            self.vals[idx[act[placed]]] = vals[act[placed]]
            act = act[~placed]
            idx[act] = (idx[act] + 1) & mask


_BITS8 = np.array([bin(b).count('1') for b in range(256)], np.int64)     # число битов в байте


def _bit_count(a):
    """Число битов каждого числа массива int64"""
    if hasattr(np, 'bitwise_count'):   # numpy 2.0 и новее
        return np.bitwise_count(a)
    return _BITS8[a.view(np.uint8)].reshape(len(a), 8).sum(1)


def _lis_tables(length):
    """Самая длинная возрастающая цепочка в линии из length клеток (до 16) считается по таблице переходов:
    множество «хвостов» цепочек (битами) и следующее значение -> новое множество (наименьший хвост >= x
    заменяется на x); значение length - не своя фишка, множество не меняется. Для линий до 12 клеток есть
    и таблица сразу на два значения. Длина цепочки - число битов множества"""
    if length > 16:
        return None
    size = 1 << length
    t = np.arange(size, dtype=np.int64)
    trans = np.empty((size, length + 1), np.int64)
    for x in range(length):
        higher = (t >> x) << x
        trans[:, x] = (t & ~(higher & -higher)) | (1 << x)
    trans[:, length] = t
    pairs = trans[trans].reshape(-1) if length <= 12 else None     # [множество, x1, x2]
    bits = np.zeros(size, np.int64)
    for k in range(length):
        bits += (t >> k) & 1
    return trans.reshape(-1), pairs, bits


def _line_keys(length):
    """Ключи для _out_of_line в линии из length клеток: [своя координата x] -> ключ, x = length - фишка
    не своя или свободная клетка. Обычно ключ - сама координата, а в линиях 17-62 клеток - биты от x
    и выше (-2^x; у не своей фишки 0)"""
    x = np.arange(length + 1, dtype=np.int64)
    if 16 < length <= 62:
        return np.where(x < length, -(np.int64(1) << np.minimum(x, 62)), 0)
    return x


def _out_of_line(keys, tables):
    """keys (L x M): ключи своих координат фишек (_line_keys) в M линиях по позициям. Для каждой линии -
    сколько своих фишек выйдут из неё: все, кроме самой длинной возрастающей цепочки"""
    length, m = keys.shape
    if tables is not None:
        trans, pairs, bits = tables
        own = (keys < length).sum(0)
        state = np.zeros(m, np.int64)
        i = 0
        if pairs is not None:
            w = length + 1
            for i in range(0, length - 1, 2):
                state = pairs[(state * w + keys[i]) * w + keys[i+1]]
            i = length - length % 2
        for i in range(i, length):
            state = trans[state * (length + 1) + keys[i]]
        return own - bits[state]
    if length <= 62:
        # множество хвостов - битами числа, у всех линий сразу: наименьший хвост >= x - младший бит среди
        # битов от x (ключ - биты от x и выше), он заменяется битом x; не своя фишка (ключ 0) ничего не меняет
        keys = np.asarray(keys, np.int64)
        tails = keys[0] & -keys[0]
        low, tmp = np.empty(m, np.int64), np.empty(m, np.int64)
        for i in range(1, length):
            np.bitwise_and(tails, keys[i], out=low)
            np.negative(low, out=tmp)
            np.bitwise_and(low, tmp, out=low)
            np.bitwise_xor(tails, low, out=tails)
            np.negative(keys[i], out=tmp)
            np.bitwise_and(tmp, keys[i], out=tmp)
            np.bitwise_or(tails, tmp, out=tails)
        return np.count_nonzero(keys, axis=0) - _bit_count(tails)
    # длинные линии: хвосты цепочек всех линий одним упорядоченным массивом (значения линии r сдвинуты
    # на r * (length + 1)), наименьший хвост >= x - двоичным поиском
    own = (keys < length).sum(0)
    off = np.arange(m, dtype=np.int64) * (length + 1)
    tails = np.repeat(off + length, length)
    for i in range(length):
        x = keys[i]
        s = np.nonzero(x < length)[0]
        key = x[s] + off[s]
        tails[np.searchsorted(tails, key)] = key
    return own - (tails.reshape(m, length) < (off + length)[:, None]).sum(1)


def beam(board, states=None, defect=None, max_width=BEAM_MAX_WIDTH, far=0.0, pull=0.0, even=False):
    """Лучевой поиск по всему полю: ход за ходом остаются «ширина» лучших расположений по оценке - сумме
    взвешенных расстояний фишек до мест плюс конфликты в линиях (фишки своей строки в обратном порядке: все,
    кроме самой длинной упорядоченной цепочки, выйдут из строки и вернутся - ход вверх и ход вниз; то же
    для столбцов). Из расположений с одной оценкой - более дешёвые. Уже бывшие расположения не повторяются.
    В отличие от сборки по линиям, ходы выбираются по всему полю сразу, так что каждый ход старается двигать
    к месту какую-нибудь фишку: на полях 6 x 6 - 10 x 10 ходов до 20% меньше. На больших полях свободная
    клетка упирается в край, где все соседние фишки хотят от неё уйти, и поиск застревает раньше конца
    (на 20 x 20 - в самом начале).
    Кончается, когда все фишки на местах или лучшая оценка BEAM_STALL ходов подряд не улучшалась;
    в board делаются ходы до лучшего найденного расположения (остаток доделывает обычное решение).
    defect - клетка для нерешаемого поля: её фишка едет в правый нижний угол, а свободная клетка встаёт
    на её место (от угла до defect чётное число шагов). Такое расположение (P = N*M - 2) достижимо,
    и поиск может дойти до конца, а не застрять у недостижимого конечного расположения.
    far - добавка к расстоянию фишки: far * d^2 (d - расстояние в ходах самой дешёвой цены), так что дальние
    фишки едут к местам раньше, пока поле ещё не собрано и везти их дёшево. pull - добавка при выборе лучших
    за расстояние свободной клетки до середины фишек не на местах (pull * расстояние), чтобы она не уходила
    в угол, где все соседние фишки хотят от неё уйти. С ними поиск реже застревает на полях 8 x 8 - 12 x 12,
    но на каком поле какая добавка лучше - не угадать, поэтому пробуются несколько (BEAM_FAR_VARIANTS).
    even - оценка без цен направлений (каждый шаг фишки - по самой дешёвой цене), лучшие - по оценке плюс
    стоимость. При разных ценах обычная оценка ценит шаг в дорогую сторону выше, и свободная клетка
    уезжает к одному краю поля (при ценах 2 1 1 1 - к нижнему) и застревает там
    Все расположения уровня обрабатываются сразу, массивами numpy: в 5-6 раз быстрее, чем по одному"""
    rows, cols, n = board.rows, board.cols, board.size
    if n > 1 << 16:     # номер в расположении - не больше двух байт
        return
    if states is None:
        states = BEAM_STATES_PER_CELL * n
    blank = n - 1   # в расположении фишка t - это номер t-1 (клетка её места), свободная клетка - n-1
    rc = board.route_cost
    c_up, c_down, c_left, c_right = (rc[d] for d in (ud.UP_IVAL, ud.DOWN_IVAL, ud.LEFT_IVAL, ud.RIGHT_IVAL))
    step = np.array((c_down, c_up, c_right, c_left), np.int64)
    unit = min((c for c in (c_up, c_down, c_left, c_right) if c > COST_SCALE // 2), default=1)    # самый дешёвый ход
    if even:
        c_up = c_down = c_left = c_right = unit
    v_pen, h_pen = c_up + c_down, c_left + c_right
    row_of, col_of = board.row_of, board.col_of
    home = list(range(n-1))     # home[k] - клетка, куда должна приехать фишка номер k
    if defect is not None:
        home[defect] = n-1
    home_r = np.array([row_of[q] for q in home] + [-1], np.int64)     # у свободной клетки -1
    home_c = np.array([col_of[q] for q in home] + [-1], np.int64)
    cell_r, cell_c = np.array(row_of, np.int64), np.array(col_of, np.int64)
    # dist[k, q] - взвешенное расстояние фишки номер k из клетки q до места (у свободной клетки 0)
    dr = home_r[:n-1, None] - cell_r[None, :]
    dc = home_c[:n-1, None] - cell_c[None, :]
    dist = np.zeros((n, n), np.int64)
    dist[:n-1] = np.where(dr > 0, dr * c_down, -dr * c_up) + np.where(dc > 0, dc * c_right, -dc * c_left)
    if far:
        dist += np.rint(far * unit * (dist / unit) ** 2).astype(np.int64)
    # ход свободной клетки z в соседнюю клетку z + offs[d] (фишка оттуда едет в z за step[d]);
    # закреплённые клетки не трогаются
    offs = np.array((-cols, cols, -1, 1), np.int64)
    locked = np.frombuffer(bytes(board.locked), np.uint8).astype(bool)
    valid = np.stack((cell_r > 0, cell_r + 1 < rows, cell_c > 0, cell_c + 1 < cols), axis=1)
    for d in range(4):
        ok = valid[:, d]
        valid[ok, d] = ~locked[np.arange(n)[ok] + offs[d]]
    # вклад «номер t в клетке q» в хеш (умножения по модулю 2^64)
    zob = ((np.arange(n * n, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(0x632BE59BD9B4E019))
           * np.uint64(0xBF58476D1CE4E5B9)).reshape(n, n)
    zob_blank = zob[:, blank].copy()
    # ключ своей координаты фишки в линии (_line_keys): row_key[r, k] - по столбцу места фишки k, если оно
    # в строке r, иначе ключ не своей фишки; у свободной клетки (k = blank) - тоже
    own_c = np.where(home_r[None, :] == np.arange(rows)[:, None], home_c[None, :], cols)
    own_r = np.where(home_c[None, :] == np.arange(cols)[:, None], home_r[None, :], rows)
    row_key, col_key = _line_keys(cols)[own_c], _line_keys(rows)[own_r]
    row_tab, col_tab = _lis_tables(cols), _lis_tables(rows)
    row_idx = np.arange(rows)[:, None] * cols + np.arange(cols)[None, :]      # клетки строк
    col_idx = np.arange(cols)[:, None] + np.arange(rows)[None, :] * cols      # клетки столбцов

    start = np.array([blank if t == EMPTY else t-1 for t in board.cells], np.int64)
    # уровень: расположения S (по строке на расположение), свободная клетка Z, оценка H, стоимость G, хеш C,
    # откуда пришла свободная клетка BACK, сколько фишек выйдут из каждой строки LR и каждого столбца LC
    LR = _out_of_line(row_key[np.arange(rows)[:, None], start[row_idx]].T, row_tab)[None, :].astype(np.int8)
    LC = _out_of_line(col_key[np.arange(cols)[:, None], start[col_idx]].T, col_tab)[None, :].astype(np.int8)
    h0 = int(dist[start, np.arange(n)].sum()) + v_pen * int(LR.sum()) + h_pen * int(LC.sum())
    tiles = start != blank
    md = int((np.abs(home_r[start] - cell_r) + np.abs(home_c[start] - cell_c))[tiles].sum())   # без цен
    width = max(1, min(max_width, states // (2*md + 10)))
    # расположения уровня - в строках row таблицы S на ширину луча: первый выбранный потомок расположения
    # берёт его строку, остальные - копии в свободных строках (копировать весь уровень дорого на больших полях)
    S = np.empty((width, n), np.uint8 if n <= 256 else np.uint16)
    S[0] = start
    row = np.zeros(1, np.int64)
    LR0, LC0 = LR, LC
    LR, LC = np.empty((width, rows), np.int8), np.empty((width, cols), np.int8)
    LR[0], LC[0] = LR0[0], LC0[0]
    Z = np.array([board.blank], np.int64)
    H = np.array([h0], np.int64)
    G = np.array([0], np.int64)
    if pull:
        # сумма строк SY и столбцов SX клеток фишек не на местах, их число M
        away = (dist > 0).astype(np.int64)
        w0 = away[start, np.arange(n)]
        SX, SY, M = (np.array([int((w0 * v).sum())], np.int64) for v in (cell_c, cell_r, np.ones(n, np.int64)))
    C = np.array([np.bitwise_xor.reduce(zob[np.arange(n), start])], np.uint64)
    # хеши линий: RK[., r] - по своим фишкам строки r (фишка k в клетке q даёт zob[q, k]), CK - столбцов.
    # Число выходящих из линии фишек зависит только от её своих фишек, и одни и те же линии встречаются снова
    # и снова (на 20 x 20 из 40 млн линий новых 0,65%): оно запоминается по хешу линии (memo)
    RK, CK = np.zeros((width, rows), np.uint64), np.zeros((width, cols), np.uint64)
    zs = zob[np.arange(n), start]
    a = home_r[start] == cell_r
    np.bitwise_xor.at(RK[0], cell_r[a], zs[a])
    a = home_c[start] == cell_c
    np.bitwise_xor.at(CK[0], cell_c[a], zs[a])
    memo = _LineMemo()
    BACK = np.array([-1], np.int64)
    seen = _CodeSet(width * min(2*md + 10 + BEAM_STALL, BEAM_SEEN_LEVELS))
    seen.add(C)
    parents = []    # по ходам: номер родителя в прошлом уровне * 4 + направление хода свободной клетки
    best = (h0, 0, 0, 0)    # (оценка, стоимость, номер хода, номер в уровне)

    def conflicts(A, lines, codes, enter, pos, key, idx, tab):
        """Сколько своих фишек выйдут из линии места фишки K у новых расположений A: lines - номера этих линий
        (строк или столбцов), codes - их хеши, enter - K входит в линию (иначе выходит), pos - позиция хода
        в линии. Запомненное - по хешу, новые линии считаются (_out_of_line) по одной на хеш: линия прошлого
        расположения, на месте хода - фишка K или свободная клетка; все сразу, по позициям"""
        out, known = memo.get(codes)
        new = np.nonzero(~known)[0]
        if len(new):
            fresh, first, back = np.unique(codes[new], return_index=True, return_inverse=True)
            one = new[first]
            B, lb = A[one], lines[one]
            keys = key[lb[None, :], S.reshape(-1)[(RP[B] * n)[None, :] + idx[lb].T]]
            keys[pos[one], np.arange(len(B))] = key[lb, np.where(enter[one], K[B], blank)]
            counted = _out_of_line(keys, tab)
            memo.put(fresh, counted)
            out[new] = counted[back]
        return out

    while best[0] > 0 and len(parents) - best[2] <= BEAM_STALL:
        J = Z[:, None] + offs[None, :]
        P, D = np.nonzero(valid[Z] & (J != BACK[:, None]))    # по родителям, у каждого - по направлениям
        if not len(P):
            break
        Jd, Zd = J[P, D], Z[P]
        RP = row[P]
        K = S[RP, Jd].astype(np.int64)
        zJ, zZ = zob[Jd, K], zob[Zd, K]     # фишка K в клетке J (до хода) и в клетке Z (после)
        NC = C[P] ^ zJ ^ zZ ^ zob_blank[Zd] ^ zob_blank[Jd]
        NG = G[P] + step[D]
        NH = H[P] - dist[K, Jd] + dist[K, Zd]
        # порядок фишек меняется только в линии места фишки K, если K входит в неё или выходит
        zr, zc = cell_r[Zd], cell_c[Zd]
        vert = D < 2
        r, c = home_r[K], home_c[K]
        conf = np.full(len(P), -1, np.int64)   # новое число выходящих из этой линии
        A = np.nonzero(vert & ((r == zr) | (r == cell_r[Jd])))[0]
        if len(A):
            ra = r[A]
            enter = ra == zr[A]
            codes = RK[RP[A], ra] ^ np.where(enter, zZ[A], zJ[A])
            conf[A] = conflicts(A, ra, codes, enter, zc[A], row_key, row_idx, row_tab)
            NH[A] += v_pen * (conf[A] - LR[RP[A], ra])
        A = np.nonzero(~vert & ((c == zc) | (c == cell_c[Jd])))[0]
        if len(A):
            ca = c[A]
            enter = ca == zc[A]
            codes = CK[RP[A], ca] ^ np.where(enter, zZ[A], zJ[A])
            conf[A] = conflicts(A, ca, codes, enter, zr[A], col_key, col_idx, col_tab)
            NH[A] += h_pen * (conf[A] - LC[RP[A], ca])
        rank = NH + NG if even else NH
        if pull:
            wb, wa = away[K, Jd], away[K, Zd]
            NSX = SX[P] + wa * cell_c[Zd] - wb * cell_c[Jd]
            NSY = SY[P] + wa * cell_r[Zd] - wb * cell_r[Jd]
            NM = M[P] + wa - wb
            off = (np.abs(cell_c[Jd] * NM - NSX) + np.abs(cell_r[Jd] * NM - NSY)) / np.maximum(NM, 1)
            rank = rank + np.rint(pull * unit * off).astype(np.int64)
        # лучшие по (оценка, стоимость, хеш). Одинаковые расположения (оценка у них одна) идут подряд
        # по стоимости, из них берётся первое - самое дешёвое, из равных - встреченное первым (сортировка
        # устойчивая). Сортируются только лучшие с запасом (остальные - если запаса не хватит); уже бывшие
        # расположения редки, так что они отсеиваются только среди лучших, пока не наберётся ширина луча
        gmax = int(NG.max())
        key = rank * (gmax + 1) + NG if int(rank.max()) * (gmax + 1) + gmax < 1 << 62 else None
        spare = width + width // 16 + 16
        if key is None or len(P) <= 2 * spare:
            ranked, tail = np.lexsort((NC, NG, rank)), None
        else:
            head = key <= np.partition(key, spare)[spare]
            tail = np.nonzero(~head)[0]
            head = np.nonzero(head)[0]
            ranked = head[np.lexsort((NC[head], key[head]))]
        chosen, taken, done = [], 0, 0
        while taken < width:
            if done == len(ranked):
                if tail is None:
                    break
                ranked, tail = np.concatenate((ranked, tail[np.lexsort((NC[tail], key[tail]))])), None
                continue
            part = ranked[done:done + width - taken + 16]
            done += len(part)
            codes = NC[part]
            first = np.sort(np.unique(codes, return_index=True)[1])
            part, codes = part[first], codes[first]
            fresh = ~seen.contains(codes)
            part, codes = part[fresh][:width - taken], codes[fresh][:width - taken]
            seen.add(codes)
            chosen.append(part)
            taken += len(part)
        if not taken:
            break
        sel = np.concatenate(chosen)
        Ps, Js = P[sel], Jd[sel]
        first = np.unique(Ps, return_index=True)[1]
        new = np.empty(len(sel), np.int64)
        new[first] = row[Ps[first]]
        if len(first) < len(sel):
            copy = np.ones(len(sel), bool)
            copy[first] = False
            copy = np.nonzero(copy)[0]
            free = np.ones(len(S), bool)
            free[new[first]] = False
            free = np.nonzero(free)[0][:len(copy)]
            new[copy] = free
            src = row[Ps[copy]]
            for T in (S, LR, LC, RK, CK):
                T[free] = T[src]
        row = new
        S[row, Zd[sel]] = K[sel]
        S[row, Js] = blank
        conf, vs = conf[sel], vert[sel]
        rs, cs = r[sel], c[sel]
        a = np.nonzero((conf >= 0) & vs)[0]
        LR[row[a], rs[a]] = conf[a]
        a = np.nonzero((conf >= 0) & ~vs)[0]
        LC[row[a], cs[a]] = conf[a]
        # фишка K ушла из клетки J и встала в клетку Z: хеши линий её места, если она была или стала в них
        zJs, zZs, Zs = zJ[sel], zZ[sel], Zd[sel]
        RK[row, rs] ^= np.where(cell_r[Js] == rs, zJs, np.uint64(0)) ^ np.where(cell_r[Zs] == rs, zZs, np.uint64(0))
        CK[row, cs] ^= np.where(cell_c[Js] == cs, zJs, np.uint64(0)) ^ np.where(cell_c[Zs] == cs, zZs, np.uint64(0))
        BACK, Z = Zd[sel], Js
        H, G, C = NH[sel], NG[sel], NC[sel]
        parents.append((Ps.astype(np.uint32) << np.uint32(2)) | D[sel].astype(np.uint32))
        i = 0
        if pull:
            SX, SY, M = NSX[sel], NSY[sel], NM[sel]
            i = int(np.lexsort((G, H))[0])     # лучшее по оценке без добавки
        if (int(H[i]), int(G[i])) < best[:2]:
            best = (int(H[i]), int(G[i]), len(parents), i)
    seen.release()
    path, depth, i = [], best[2], best[3]
    while depth > 0:
        v = int(parents[depth-1][i])
        path.append(v & 3)
        i = v >> 2
        depth -= 1
    z = board.blank
    for d in reversed(path):
        z += int(offs[d])
        board.step_blank(z)


def _sorted_unique(a):
    """Разные значения массива по возрастанию. np.unique без return_index в numpy 2.x считает через хеши:
    на сотнях тысяч чисел в 30-40 раз медленнее сортировки"""
    if not len(a):
        return a
    a = np.sort(a)
    return a[np.concatenate(([True], a[1:] != a[:-1]))]


def _grid_steps(rows, cols):
    """steps[e, c] - соседняя с c клетка в направлении e (0 вверх, 1 вниз, 2 влево, 3 вправо; порядок цен
    в COST), 16 - «клетка» за краем поля (у steps 17 столбцов, чтобы брать и её соседей)"""
    steps = np.full((4, 17), 16, np.int64)
    for c in range(rows * cols):
        r, q = divmod(c, cols)
        if r > 0:
            steps[0, c] = c - cols
        if r < rows - 1:
            steps[1, c] = c + cols
        if q > 0:
            steps[2, c] = c - 1
        if q < cols - 1:
            steps[3, c] = c + 1
    return steps


_free_regions_cache = {}


def _free_regions(rows, cols, k):
    """Связные области клеток поля, не занятых k фишками шаблона: reg[mask*17 + c] - номер области клетки c
    (mask - биты клеток шаблона; у клеток шаблона -1, у «клетки» 16 за краем -2), и сколько битов нужно
    под номер области. Зависит только от размеров поля - строится один раз"""
    key = (rows, cols, k)
    if key not in _free_regions_cache:
        n = rows * cols
        steps = _grid_steps(rows, cols)
        nbrs = [[int(y) for y in steps[:, c] if y < 16] for c in range(n)]
        reg = np.full((1 << n, 17), -1, np.int8)
        reg[:, 16] = -2
        most = 1
        for occ in combinations(range(n), k):
            mask = sum(1 << c for c in occ)
            row = reg[mask]
            count = 0
            for c in range(n):
                if mask >> c & 1 or row[c] >= 0:
                    continue
                row[c] = count
                stack = [c]
                while stack:
                    for y in nbrs[stack.pop()]:
                        if not mask >> y & 1 and row[y] < 0:
                            row[y] = count
                            stack.append(y)
                count += 1
            most = max(most, count)
        _free_regions_cache[key] = (reg.ravel(), max(1, (most - 1).bit_length()))
    return _free_regions_cache[key]


def _pattern_db(steps, costs, goal_sets, regions):
    """База шаблона для оценки точного поиска: наименьшая стоимость ходов фишек шаблона (ходы остальных
    фишек бесплатны), чтобы от данного расположения фишек шаблона прийти к ближайшему из goal_sets
    (кортежи клеток его фишек). Обратный Дейкстра по корзинам стоимости. Свободная клетка бесплатно ходит
    по своей связной области клеток не из шаблона, поэтому состояние - клетки фишек шаблона (по 4 бита)
    и номер области свободной клетки; в базе - минимум по областям, индекс - клетки фишек по 4 бита"""
    reg, rbits = regions
    k = len(goal_sets[0])
    sh = [rbits + 4 * (k-1-i) for i in range(k)]
    rmask = (1 << rbits) - 1
    dist = np.full(1 << (4*k + rbits), 0xFFFF, np.uint16 if max(costs) < 300 else np.uint32)
    starts = []
    for goals in goal_sets:
        base = sum(g << s for g, s in zip(goals, sh))
        mask = sum(1 << g for g in goals)
        starts += [base | r for r in range(int(reg[mask*17:mask*17 + 16].max()) + 1)]
    starts = np.array(starts, np.int64)
    dist[starts] = 0
    buckets = {0: [starts]}
    one = np.int64(1)
    while buckets:
        d = min(buckets)
        front = _sorted_unique(np.concatenate(buckets.pop(d)))
        front = front[dist[front] == d]
        while len(front):
            r = (front & rmask).astype(np.int8)
            cells = [(front >> s) & 15 for s in sh]
            mask = np.zeros(len(front), np.int64)
            for y in cells:
                mask |= one << y
            m17 = mask * 17
            same = []
            for i, s in enumerate(sh):
                y = cells[i]
                for e in range(4):
                    # раньше фишка стояла на соседней клетке b из области свободной клетки и пришла на y
                    # (ход против направления e), свободная клетка была на y
                    b = steps[e][y]
                    ok = reg[m17 + b] == r
                    if not ok.any():
                        continue
                    fo, yo, bo = front[ok], y[ok], b[ok]
                    m2 = mask[ok] ^ (one << yo) ^ (one << bo)
                    ns = (fo & ~rmask) + ((bo - yo) << s) + reg[m2*17 + yo]
                    nd = d + costs[e ^ 1]
                    ns = ns[dist[ns] > nd]
                    if len(ns):
                        dist[ns] = nd
                        if nd == d:
                            same.append(ns)
                        else:
                            buckets.setdefault(nd, []).append(ns)
            front = _sorted_unique(np.concatenate(same)) if same else ()
    return dist.reshape(-1, 1 << rbits).min(axis=1)


class _CostMap:
    """Стоимости g лучших найденных путей к расположениям для точного поиска: ключ - перемешанный код
    расположения (не 0, как в _CodeSet), открытая адресация. Ключи приходят пачками разных по возрастанию,
    так что таблица читается и пишется почти по порядку"""
    LOAD = 0.7

    def __init__(self, bits=20):
        self._alloc(bits)

    def _alloc(self, bits):
        self.bits = bits
        self.keys = np.zeros(1 << bits, np.uint64)
        self.g = np.zeros(1 << bits, np.int32)
        self.count = 0

    def find(self, keys):
        """Места ключей: где ключ лежит или первое пустое место на его пути"""
        idx = (keys >> np.uint64(64 - self.bits)).astype(np.int64)
        mask = (1 << self.bits) - 1
        table = self.keys
        k = table[idx]
        act = np.nonzero((k != keys) & (k != 0))[0]
        while len(act):
            idx[act] = (idx[act] + 1) & mask
            k = table[idx[act]]
            act = act[(k != keys[act]) & (k != 0)]
        return idx

    def _insert(self, keys, idx, g):
        """Новые разные ключи, idx - первые пустые места на их путях"""
        table = self.keys
        mask = (1 << self.bits) - 1
        act = np.arange(len(keys))
        while len(act):
            table[idx[act]] = keys[act]     # из нескольких ключей на одно место записывается один
            ok = table[idx[act]] == keys[act]
            self.g[idx[act[ok]]] = g[act[ok]]
            act = busy = act[~ok]
            while len(busy):
                idx[busy] = (idx[busy] + 1) & mask
                busy = busy[table[idx[busy]] != 0]
        self.count += len(keys)

    def update(self, keys, g):
        """Разные ключи по возрастанию: записываются новые и те, у которых g меньше записанного.
        Возвращает маску записанных"""
        if self.count + len(keys) > (1 << self.bits) * self.LOAD:
            used = self.keys != 0
            old, old_g = self.keys[used], self.g[used]
            bits = self.bits
            while (1 << bits) * self.LOAD < self.count + len(keys):
                bits += 1
            self._alloc(bits)
            self._insert(old, self.find(old), old_g)
        idx = self.find(keys)
        found = np.nonzero(self.keys[idx] == keys)[0]
        better = np.ones(len(keys), bool)
        better[found] = g[found] < self.g[idx[found]]
        up = found[better[found]]
        self.g[idx[up]] = g[up]
        new = np.nonzero(self.keys[idx] != keys)[0]
        if len(new):
            self._insert(keys[new], idx[new], g[new])
        return better

    def get(self, key):
        """g ключа или None"""
        k = np.array([key], np.uint64)
        i = int(self.find(k)[0])
        return int(self.g[i]) if self.keys[i] == k[0] else None


def _pattern_sets(rows, cols):
    """Два разбиения фишек на шаблоны до PATTERN_TILES фишек: у 4 x 4 - PATTERNS_4X4, у других полей -
    фишки подряд по столбцам и по строкам"""
    if (rows, cols) == (4, 4):
        return PATTERNS_4X4
    n = rows * cols
    sets = []
    for order in ([r*cols + c for c in range(cols) for r in range(rows)],
                  [r*cols + c for r in range(rows) for c in range(cols)]):
        tiles = [c+1 for c in order if c != n-1]
        sets.append(tuple(tuple(tiles[i:i+PATTERN_TILES]) for i in range(0, len(tiles), PATTERN_TILES)))
    return tuple(sets)


def _join(batches):
    """Пачки расположений точного поиска (коды, свободная клетка, прошлый шаг, индексы баз, g) - в одну"""
    if len(batches) == 1:
        return batches[0]
    return tuple(np.concatenate([b[i] for b in batches], axis=1 if i == 3 else 0) for i in range(5))


def exact_search_fits(rows, cols):
    """Поле, которое решается точным поиском"""
    n, narrow = rows * cols, min(rows, cols)
    return EXACT_MAX_CELLS < n <= EXACT_SEARCH_MAX_CELLS and narrow >= 2 and \
        (narrow > 2 or n <= EXACT_SEARCH_NARROW_CELLS)


def exact_search(field, costs, bound):
    """Точный поиск (A*) лучшего конца решения. Концы: у решаемого поля - собранное поле, у нерешаемого -
    расположения с P = N*M - 2: в правом нижнем углу фишка одной из клеток на чётном расстоянии от угла,
    свободная клетка на её месте. У решаемого поля такие же расположения с клеткой на нечётном расстоянии
    (P на 1 меньше) - тоже концы, если по сумме расстояний фишек они могут оказаться выгоднее. Цена конца -
    стоимость ходов + 100 * (P_max - P); ищутся концы с ценой меньше bound (цены лучшего уже найденного
    решения). Оценка - наибольшая по двум разбиениям фишек на шаблоны сумма баз шаблонов (_pattern_db);
    для конца с фишкой в углу у шаблона с этой фишкой своя база - до ближайшего такого конца.
    Возвращает (ходы, True) - лучший конец найден, (None, True) - конца дешевле bound нет,
    (None, False) - поиск не закончен (предел числа расположений или нулевая цена хода)"""
    rows, cols = field.shape
    n = rows * cols
    costs = [int(c) for c in costs]     # U D L R - направление фишки
    if min(costs) < 1:
        return None, False
    steps = _grid_steps(rows, cols)
    cells = [0 if v == EMPTY else int(v) for v in field.flatten()]
    pos = {t: i for i, t in enumerate(cells)}
    solvable = ch.is_solvable(field)
    corner = n - 1

    # клетки, фишка которых может уйти в угол (свободная клетка - на её место): у нерешаемого поля -
    # на чётном расстоянии от угла, у решаемого - на нечётном
    far = [c for c in range(n-1) if (rows-1 - c // cols + cols-1 - c % cols) % 2 == solvable]
    if solvable:
        md = sum(_weighted_distance(pos[t], t-1, cols, costs) for t in range(1, n))
        lb = min(md - _weighted_distance(pos[c+1], c, cols, costs) + _weighted_distance(pos[c+1], corner, cols, costs)
                 for c in far)
        if lb + ud.TILE_REWARD >= bound:
            far = []
    goal = list(range(1, n)) + [0]
    ends = [(goal, 0)] if solvable else []
    for c in far:
        end = goal[:]
        end[corner], end[c] = c+1, 0
        ends.append((end, ud.TILE_REWARD if solvable else 0))

    # базы шаблонов: обычные (фишки на местах) и для концов с фишкой в углу
    sets = _pattern_sets(rows, cols)
    groups = [g for s in sets for g in s]
    weight = np.zeros((len(groups), 16), np.int32)      # вклад клетки фишки в индекс базы её шаблона
    for gi, group in enumerate(groups):
        for j, t in enumerate(group):
            weight[gi, t] = 16 ** (len(group) - 1 - j)
    regions = {}

    def pattern_db(goal_sets):
        k = len(goal_sets[0])
        if k not in regions:
            regions[k] = _free_regions(rows, cols, k)
        return _pattern_db(steps, costs, goal_sets, regions[k])

    base = [pattern_db([tuple(t-1 for t in group)]) for group in groups]
    moved = {c+1 for c in far}
    other = [pattern_db([tuple(corner if t == m else t-1 for t in group) for m in group if m in moved])
             if moved & set(group) else None for group in groups]
    parts, gi = [], 0
    for s in sets:
        parts.append(range(gi, gi + len(s)))
        gi += len(s)

    def heuristic(gidx):
        h = None
        for part in parts:
            vals = [base[gi][gidx[gi]] for gi in part]
            s = vals[0].astype(np.int64)
            for v in vals[1:]:
                s += v
            if far:
                extra = None
                for gi, v in zip(part, vals):
                    if other[gi] is not None:
                        e = other[gi][gidx[gi]] - v.astype(np.int64)
                        extra = e if extra is None else np.minimum(extra, e)
                s += np.minimum(extra + ud.TILE_REWARD, 0) if solvable else extra
            h = s if h is None else np.maximum(h, s)
        return h

    def encode(board):
        return sum(t << 4*i for i, t in enumerate(board))

    mix = _CodeSet._mix
    bonus = {int(k): b for k, (_, b) in zip(mix(np.array([encode(e) for e, _ in ends], np.uint64)), ends)}
    end_keys = np.array(list(bonus), np.uint64)
    start = encode(cells)
    gidx = np.zeros((len(groups), 1), np.int32)
    for i, t in enumerate(cells):
        gidx[:, 0] += i * weight[:, t]
    h0 = int(heuristic(gidx)[0])
    if h0 >= bound:
        return None, True
    seen = _CostMap()
    seen.update(mix(np.array([start], np.uint64)), np.zeros(1, np.int32))
    single = lambda v, t: np.array([v], t)
    # очередь: по цене f - пачки (коды, свободная клетка, прошлый шаг свободной клетки (4 - нет), индексы баз, g)
    buckets = {h0: [(single(start, np.uint64), single(pos[0], np.int8), single(4, np.int8), gidx,
                     single(0, np.int32))]}
    step_cost = np.array([costs[d ^ 1] for d in range(4)], np.int32)    # свободная клетка шагает по d
    nbr = steps[:, :n].T.astype(np.int8)
    shift = np.arange(17, dtype=np.uint64) * np.uint64(4)
    allowed = np.ones((5, 4), bool)         # [прошлый шаг, шаг]: без шага назад
    for d in range(4):
        allowed[d, d ^ 1] = False
    best, best_code = bound, None
    while buckets:
        f = min(buckets)
        if f >= best:
            break
        code, z, back, gidx, g = _join(buckets.pop(f))
        keys = mix(code)
        live = seen.g[seen.find(keys)] == g         # устаревшие записи (к расположению нашёлся путь дешевле)
        if not live.all():
            code, z, back, gidx, g, keys = code[live], z[live], back[live], gidx[:, live], g[live], keys[live]
            if not len(code):
                continue
        for i in np.nonzero(np.isin(keys, end_keys))[0]:
            if int(g[i]) + bonus[int(keys[i])] < best:
                best, best_code = int(g[i]) + bonus[int(keys[i])], int(code[i])
        if f >= best:
            break
        if seen.count > EXACT_SEARCH_STATES:
            return None, False
        # шаги свободной клетки: фишка из соседней клетки x едет в свободную клетку z
        kids = []
        for d in range(4):
            x = nbr[z, d]
            ok = (x < 16) & allowed[back, d]
            if not ok.any():
                continue
            c, zo, xo = code[ok], z[ok], x[ok]
            sx, sz = shift[xo], shift[zo]
            tile = (c >> sx) & np.uint64(15)
            kids.append((c ^ (tile << sx) ^ (tile << sz), xo, np.full(len(c), d, np.int8),
                           gidx[:, ok] + (zo - xo) * weight[:, tile.astype(np.int64)], g[ok] + step_cost[d]))
        code, z, back, gidx, g = _join(kids)
        # одинаковые расположения: одно, с наименьшим g
        keys = mix(code)
        o = np.argsort(keys)
        ks = keys[o]
        first = np.ones(len(ks), bool)
        first[1:] = ks[1:] != ks[:-1]
        if not first.all():
            st = np.nonzero(first)[0]
            ln = np.diff(np.append(st, len(ks)))
            multi, ml = st[ln > 1], ln[ln > 1]
            member = np.repeat(multi, ml) + np.arange(ml.sum()) - np.repeat(np.cumsum(ml) - ml, ml)
            srt = np.lexsort((g[o[member]], np.repeat(np.arange(len(multi)), ml)))
            o[multi] = o[member[srt[np.cumsum(ml) - ml]]]
        o, ks = o[first], ks[first]
        code, z, back, gidx, g = code[o], z[o], back[o], gidx[:, o], g[o]
        fc = np.maximum(g + heuristic(gidx), f)
        keep = np.nonzero(fc < best)[0]
        keep = keep[seen.update(ks[keep], g[keep])]
        if not len(keep):
            continue
        code, z, back, gidx, g, fc = code[keep], z[keep], back[keep], gidx[:, keep], g[keep], fc[keep]
        lo, hi = int(fc.min()), int(fc.max())
        for v in range(lo, hi + 1) if hi - lo < 32 else _sorted_unique(fc).tolist():
            m = np.nonzero(fc == v)[0]
            if len(m):
                buckets.setdefault(v, []).append((code[m], z[m], back[m], gidx[:, m], g[m]))
    if best_code is None:
        return None, True
    # путь назад по g: предыдущее расположение - соседнее, у которого g + цена хода = g текущего
    path, code = [], best_code
    g = seen.get(int(mix(np.array([code], np.uint64))[0]))
    while code != start:
        board = [code >> 4*i & 15 for i in range(n)]
        x = board.index(0)
        for d in range(4):
            y = int(nbr[x, d])      # свободная клетка пришла на x с y шагом d ^ 1
            if y == 16:
                continue
            prev = code ^ board[y] << 4*y ^ board[y] << 4*x
            gp = seen.get(int(mix(np.array([prev], np.uint64))[0]))
            if gp is not None and gp + step_cost[d ^ 1] == g:
                break
        else:
            return None, False
        path.append(x)
        code, g = prev, gp
    board = Board(field, np.array(costs))
    for x in reversed(path):
        board.step_blank(x)
    return board.moves, True


def deep_polish(field, costs, moves, conflicts=True):
    """Переоптимизация в прямоугольниках до 4 x 4 (3 x 5, 5 x 3) участками до 24-40 ходов. Каждый поиск
    дороже, чем в polish, поэтому чем короче решение, тем больше проходов и длиннее участки: на малых полях
    решение укорачивается на 10-25%, на полях 20 x 20 и больше - на 0,5%. На коротких решениях поиски
    длинные, и в них окупается более точная оценка (конфликты в линиях): малые поля решаются на 15-20%
    быстрее. На длинных решениях поиски в основном короткие, там она только добавляет время.
    conflicts=False - и на коротких решениях без неё (так было до её появления): поиски тогда находят
    другие пути, и на части полей результат выходит дешевле"""
    if len(moves) > DEEP_POLISH_LIGHT_MOVES:
        return polish(field, costs, moves, DEEP_POLISH_SHAPES, 5000, 24)
    heavy = len(moves) <= DEEP_POLISH_HEAVY_MOVES
    # (предел состояний в поиске, длина участка, сколько раз повторять, пока проход что-то даёт)
    levels = [(20000, 30, 3 if heavy else 2)] + ([(50000, 40, 2)] if heavy else [])
    cost_of = {d: int(costs[ud.intdir2costidx[d]]) for d in ud.intdir2costidx}

    def price(m):
        return sum(cost_of[d] for _, d in m), len(m)

    current = price(moves)
    conflicts = heavy and conflicts
    for node_limit, max_len, repeats in levels:
        for _ in range(repeats):
            shorter = polish(field, costs, moves, DEEP_POLISH_SHAPES, node_limit, max_len, conflicts, _window_results)
            if price(shorter) >= current:
                break
            moves, current = shorter, price(shorter)
    return moves


def construct(field, costs, give_up=False, away=(AWAY_OTHER, AWAY_LINE), col_first=False):
    """Сборка поля N x M (N, M >= 2) без обрезки. Если ходы дешевле 100 / 21 (последний блок окупается целиком),
    для решаемого поля собираются все фишки, для нерешаемого - все, кроме одной.
    give_up=True: сборка бросается, как только видно, что она не окупится (на больших случайных полях
    фишки в начале сборки едут издалека и стоят больше 100). Прогноз: стоимость фишки растёт с размером
    оставшейся области, коэффициент берётся из уже собранных линий.
    away - веса добавки за сдвиг фишек (прочих и текущей линии), col_first - у квадратной области собирать
    сначала столбец: другие веса и порядок дают другую сборку, из нескольких вариантов берётся лучший"""
    return _construct_board(field, costs, give_up, away, col_first)[0].moves


def _construct_board(field, costs, give_up=False, away=(AWAY_OTHER, AWAY_LINE), col_first=False, stop_cells=0,
                     between=None, between_cells=0):
    """Сборка по линиям (construct); если stop_cells, она останавливается, когда не собранная область
    (правый нижний угол поля от клетки r0, c0) - не больше stop_cells клеток. Возвращает board, r0, c0.
    between(board, r0, c0) - что ещё делать перед каждой линией, когда область не больше between_cells клеток;
    True - все фишки, какие можно, на местах"""
    board = Board(field, costs)
    # все фишки области ещё предстоит поставить, поэтому сдвиг фишки от её места обходится
    # примерно в один будущий шаг «лесенкой»: из путей свободной клетки выбираются те, что сдвигают фишки к местам.
    # Фишки текущей линии ставятся вот-вот, их сдвиг важнее
    step = min(board.step_lb_v, board.step_lb_h)
    board.away = [max(2, away[0] * step)] * board.size
    r0, c0 = _construct_lines(board, 0, 0, give_up, away[1], col_first, stop_cells, between, between_cells)
    return board, r0, c0


def _construct_lines(board, r0, c0, give_up=False, away_line=AWAY_LINE, col_first=False, stop_cells=0, between=None,
                     between_cells=0, skip_between=False):
    """Цикл сборки по линиям _construct_board с не собранной области от клетки r0, c0 (правый нижний угол поля);
    skip_between - перед первой линией between не вызывается (уже был). Возвращает r0, c0, где остановилась"""
    rows, cols = board.rows, board.cols
    step = min(board.step_lb_v, board.step_lb_h)
    cost_of = board.move_cost
    spent, counted, work = 0, 0, 0     # стоимость сделанных ходов, сколько ходов учтено, объём собранных линий
    lines = rows + cols - 5     # столько линий собирается до последнего блока 2 x 3 или 3 x 2
    while True:
        h, w = rows-r0, cols-c0
        _report(f'собрано линий {r0+c0} из {lines}, ходов {len(board.moves)}')
        if h*w <= stop_cells:
            break
        if between and FINAL_BLOCK_MAX_CELLS < h*w <= between_cells and not skip_between and between(board, r0, c0):
            break
        skip_between = False
        if h*w <= FINAL_BLOCK_MAX_CELLS and h <= 3 and w <= 3:
            board.solve_final_block(r0, c0)
            break
        if give_up and work:
            if len(board.moves) < counted:
                spent, counted = 0, 0
            spent += sum(cost_of[d] for _, d in board.moves[counted:])
            counted = len(board.moves)
            # F в конце сборки при прогнозе стоимости остатка (все фишки на местах)
            best_case = ud.TILE_REWARD * (board.size - 1) - spent - GIVE_UP_OPTIMISM * spent / work * _line_work(h, w)
            if best_case < 0:
                _report(f'не окупится, остановлена: собрано линий {r0+c0} из {lines}')
                break   # дальше собирать нет смысла: лучший префикс возьмётся из уже сделанного
        if h > w or h == w and not col_first:  # собираем верхний ряд (здесь h >= 3)
            for j in range(w):
                board.away[r0*cols + c0+j] = max(2, away_line * step)
            board.solve_line(lambda i, j, r0=r0, c0=c0: (r0+i)*cols + c0+j, w)
            work += w * (h + w)
            r0 += 1
        else:       # собираем левый столбец (здесь w >= 3)
            for i in range(h):
                board.away[(r0+i)*cols + c0] = max(2, away_line * step)
            board.solve_line(lambda i, j, r0=r0, c0=c0: (r0+j)*cols + c0+i, h)
            work += h * (h + w)
            c0 += 1
    return r0, c0


def _line_work(h, w):
    """Объём сборки области h x w: сумма по линиям (длина линии * (h + w) в момент её сборки)"""
    work = 0
    while not (h*w <= FINAL_BLOCK_MAX_CELLS and h <= 3 and w <= 3):
        if h >= w:
            work += w * (h + w)
            h -= 1
        else:
            work += h * (h + w)
            w -= 1
    return work


def polish(field, costs, moves, shapes=POLISH_SHAPES, node_limit=POLISH_NODE_LIMIT, max_len=None, conflicts=False,
           cache=None):
    """Удешевляет последовательность перемещений, не меняя конечного расположения фишек.
    От каждого хода берётся самый длинный участок пути свободной клетки, который целиком лежит в прямоугольнике
    одной из форм shapes, и заменяется самым дешёвым путём между теми же расположениями фишек в этом
    прямоугольнике (A*, не больше node_limit состояний). Так сокращаются лишние обходы, которые получаются,
    когда путь выбирается ради попутного сдвига фишек к их местам (около 2,5% ходов полной сборки).
    conflicts=True - поиск с оценкой по конфликтам в линиях (_box_path_lc).
    cache - словарь для результатов поисков (_window_results), чтобы не повторять одинаковые"""
    rows, cols = field.shape
    state = field.flatten().tolist()
    cost_of = {d: int(costs[ud.intdir2costidx[d]]) * COST_SCALE + 1 for d in ud.intdir2costidx}
    # шаг свободной клетки на k клеток: фишка едет навстречу (k = -cols - фишка сверху едет вниз и т.д.)
    dir_of_step = {-cols: ud.DOWN_IVAL, cols: ud.UP_IVAL, -1: ud.RIGHT_IVAL, 1: ud.LEFT_IVAL}
    step_cost = {k: cost_of[d] for k, d in dir_of_step.items()}
    tile_costs = (cost_of[ud.DOWN_IVAL], cost_of[ud.UP_IVAL], cost_of[ud.RIGHT_IVAL], cost_of[ud.LEFT_IVAL])
    offset = {ud.UP_IVAL: -cols, ud.DOWN_IVAL: cols, ud.LEFT_IVAL: -1, ud.RIGHT_IVAL: 1}
    path = [state.index(EMPTY)]     # клетки, где по очереди стоит свободная клетка
    for _, d in moves:
        path.append(path[-1] - offset[d])
    fits = {(h, w) for a, b in shapes for h in range(1, a+1) for w in range(1, b+1)}
    geometry = {}   # (h, w) -> соседи клеток прямоугольника с ценами шагов и таблица расстояний (_box_geometry)
    search = _box_path_lc if conflicts else _box_path
    start_state = state[:]
    # окно [s, e] пути двигается вперёд; границы охватывающего прямоугольника - по очередям номеров клеток
    # пути с возрастающими (для минимума) и убывающими (для максимума) строками и столбцами
    lo_r, hi_r, lo_c, hi_c = deque(), deque(), deque(), deque()

    def push(t):
        r, c = path[t] // cols, path[t] % cols
        while lo_r and path[lo_r[-1]] // cols >= r:
            lo_r.pop()
        lo_r.append(t)
        while hi_r and path[hi_r[-1]] // cols <= r:
            hi_r.pop()
        hi_r.append(t)
        while lo_c and path[lo_c[-1]] % cols >= c:
            lo_c.pop()
        lo_c.append(t)
        while hi_c and path[hi_c[-1]] % cols <= c:
            hi_c.pop()
        hi_c.append(t)

    s = e = 0
    restart = True
    failed_end = -1     # участок, который не удалось удешевить, кончается здесь: его части тоже не удешевить
    while s < len(path) - 1:
        if restart:
            for q in (lo_r, hi_r, lo_c, hi_c):
                q.clear()
            e = s
            push(s)
            restart = False
        r0, r1 = path[lo_r[0]] // cols, path[hi_r[0]] // cols
        c0, c1 = path[lo_c[0]] % cols, path[hi_c[0]] % cols
        while e + 1 < len(path) and (max_len is None or e - s < max_len):
            r, c = path[e+1] // cols, path[e+1] % cols
            nr0, nr1, nc0, nc1 = min(r0, r), max(r1, r), min(c0, c), max(c1, c)
            if (nr1-nr0+1, nc1-nc0+1) not in fits:
                break
            r0, r1, c0, c1 = nr0, nr1, nc0, nc1
            e += 1
            push(e)
        if e - s >= 3 and e > failed_end:
            h, w = r1-r0+1, c1-c0+1
            geom = geometry.get((h, w))
            if geom is None:
                geom = geometry[h, w] = _box_geometry(h, w, step_cost[-cols], step_cost[cols], step_cost[-1], step_cost[1],
                                                      tile_costs)
            start = [state[(r0+q//w)*cols + c0 + q % w] for q in range(h*w)]
            local = start[:]
            bound = 0
            for t in range(s, e):
                a, b = path[t], path[t+1]
                qa = (a//cols - r0)*w + a % cols - c0
                qb = (b//cols - r0)*w + b % cols - c0
                local[qa], local[qb] = local[qb], EMPTY
                bound += step_cost[b - a]
            if cache is None:
                new = search(geom, start, local, bound, node_limit)
            else:
                label = {v: q for q, v in enumerate(local)}
                key = (conflicts, h, w, tile_costs, label[EMPTY], tuple(label[v] for v in start), bound, node_limit)
                new = cache.get(key, _NOT_SEARCHED)
                if new is _NOT_SEARCHED:
                    if len(cache) >= WINDOW_CACHE_MAX:
                        cache.clear()
                    new = cache[key] = search(geom, start, local, bound, node_limit)
            if isinstance(new, list):
                path[s:e+1] = [(r0+q//w)*cols + c0 + q % w for q in new]
                failed_end = -1
                restart = True
                continue    # участок стал дешевле - пробуем ещё раз с того же места
            if new is None:     # доказано, что дешевле нет (а не кончился предел поиска)
                failed_end = e
        a, b = path[s], path[s+1]
        state[a], state[b] = state[b], EMPTY
        s += 1
        if progress is not None and s % 4096 == 0:
            _report(f'пройдено {100*s // len(path)}% ходов')
        for q in (lo_r, hi_r, lo_c, hi_c):
            if q[0] < s:
                q.popleft()
    out = []
    state = start_state
    for t in range(len(path) - 1):
        a, b = path[t], path[t+1]
        tile = state[b]
        state[a], state[b] = tile, EMPTY
        d = dir_of_step[b - a]
        if out and out[-1][0] == tile and out[-1][1] == OPPOSITE_DIR[d]:
            out.pop()   # фишка вернулась обратно - оба хода не нужны
        else:
            out.append([tile, d])
    return out


def _box_geometry(h, w, cost_up, cost_down, cost_left, cost_right, tile_costs):
    """Прямоугольник h x w (номер клетки q = строка * w + столбец) для _box_path: соседи клеток с ценой шага
    свободной клетки к ним, dist[g][q] - оценка стоимости пути фишки из клетки q в клетку g (взвешенное
    расстояние), сдвиги 4 бит клеток в числе-расположении по строкам и по столбцам, цены конфликтов в линиях
    (фишка уходит из строки и возвращается: ход вверх + ход вниз; из столбца: влево + вправо) и память
    для конфликтов в линиях по содержимому линии"""
    c_down, c_up, c_right, c_left = tile_costs
    n = h*w
    adj = []
    for q in range(n):
        r, c = divmod(q, w)
        nb = []
        if r > 0:
            nb.append((q-w, cost_up))
        if r+1 < h:
            nb.append((q+w, cost_down))
        if c > 0:
            nb.append((q-1, cost_left))
        if c+1 < w:
            nb.append((q+1, cost_right))
        adj.append(nb)
    dist = []
    for g in range(n):
        gr, gc = divmod(g, w)
        row = []
        for q in range(n):
            dr, dc = gr - q // w, gc - q % w
            row.append((dr*c_down if dr > 0 else -dr*c_up) + (dc*c_right if dc > 0 else -dc*c_left))
        dist.append(row)
    shift = [4*(n-1-q) for q in range(n)]                       # по строкам: клетка 0 - старшие 4 бита
    tshift = [4*(n-1-(q % w)*h - q // w) for q in range(n)]      # по столбцам (транспонированное)
    return adj, dist, shift, tshift, h, w, c_up + c_down, c_left + c_right, {}


def _line_conflicts(content, length, blank, own, goal_pos):
    """Сколько фишек линии должны выйти из неё и вернуться: фишки, чьё место в этой же линии (own),
    стоят в ней в порядке goal_pos; уйти должны все, кроме самой длинной возрастающей цепочки.
    content - номера фишек линии по 4 бита, первая клетка - старшие"""
    seq = []
    for k in range(length-1, -1, -1):
        v = (content >> 4*k) & 15
        if v != blank and own(v):
            seq.append(goal_pos(v))
    tails = []  # самая длинная возрастающая подпоследовательность
    for x in seq:
        k = bisect.bisect_left(tails, x)
        if k == len(tails):
            tails.append(x)
        else:
            tails[k] = x
    return len(seq) - len(tails)


def _box_path(geom, start, goal, bound, node_limit):
    """Самый дешёвый путь свободной клетки в прямоугольнике от расположения start до goal, если он дешевле
    bound: список номеров клеток, где по очереди стоит свободная клетка. None - такого пути нет,
    False - поиск превысил node_limit. A*, оценка - сумма взвешенных расстояний фишек до их мест в goal.
    Фишки перенумеровываются номерами своих клеток в goal, так что goal - это (0, 1, 2, ...).
    Расположение хранится одним числом (клетка q - 4 бита, первая клетка - старшие), элемент кучи - тоже
    одно число ((f * bound + h) * 16 + клетка свободной) * 16^n + расположение: числа сравниваются быстрее
    кортежей (поиск быстрее на четверть), а порядок тот же, что у кортежей (f, h, g, клетка свободной,
    расположение)"""
    adj, dist, shift = geom[:3]
    goal_q = {v: q for q, v in enumerate(goal)}
    blank = goal_q[EMPTY]
    start = [goal_q[v] for v in start]
    h0 = sum(dist[v][q] for q, v in enumerate(start) if v != blank)
    if h0 >= bound:
        return None
    bits = 4*len(goal)
    mask = (1 << bits) - 1
    code = 0
    for v in start:
        code = code*16 + v
    best = {code: 0}
    parent = {code: None}   # расположение -> (предыдущее, клетка свободной в нём)
    heap = [((h0*bound + h0)*16 + start.index(blank) << bits) | code]
    while heap:
        node_limit -= 1
        if node_limit < 0:
            return False
        item = heapq.heappop(heap)
        st = item & mask
        rest = item >> bits
        zq = rest & 15
        f, h = divmod(rest >> 4, bound)
        g = f - h
        if g > best[st]:
            continue
        if h == 0:  # все фишки на местах goal, значит и свободная клетка
            path = [zq]
            link = parent[st]
            while link is not None:
                st, z = link
                path.append(z)
                link = parent[st]
            return path[::-1]
        sz = shift[zq]
        for jq, c in adj[zq]:
            ng = g + c
            sj = shift[jq]
            v = (st >> sj) & 15
            nh = h - dist[v][jq] + dist[v][zq]
            nf = ng + nh
            if nf >= bound:
                continue
            nt = st + ((v - blank) << sz) + ((blank - v) << sj)    # фишка v из jq в zq, свободная - в jq
            if ng < best.get(nt, bound):
                best[nt] = ng
                parent[nt] = (st, zq)
                heapq.heappush(heap, ((nf*bound + nh)*16 + jq << bits) | nt)
    return None


def _box_path_lc(geom, start, goal, bound, node_limit):
    """Самый дешёвый путь свободной клетки в прямоугольнике от расположения start до goal, если он дешевле
    bound: список номеров клеток, где по очереди стоит свободная клетка. None - такого пути нет,
    False - поиск превысил node_limit. Фишки перенумеровываются номерами своих клеток в goal,
    так что goal - это (0, 1, 2, ...).
    A*, оценка - сумма взвешенных расстояний фишек до их мест в goal плюс конфликты в линиях: если две фишки
    стоят в строке, где их места, но в обратном порядке, одна из них должна выйти из строки и вернуться
    (ход вверх и ход вниз), то же для столбцов. С конфликтами поиск раскрывает вдвое меньше состояний.
    Расположение хранится числом по строкам и числом по столбцам (клетка - 4 бита): содержимое строки или
    столбца - часть числа, конфликты в линии запоминаются по содержимому. Элемент кучи - тоже одно число
    ((f * bound + h) * 16 + клетка свободной) * 16^2n + расположения: числа сравниваются быстрее кортежей"""
    adj, dist, shift, tshift, h, w, vcost, hcost, memo = geom
    n = h*w
    goal_q = {v: q for q, v in enumerate(goal)}
    blank = goal_q[EMPTY]
    start = [goal_q[v] for v in start]
    tables = memo.get(blank)
    if tables is None:  # конфликты в строке r / столбце c по содержимому
        tables = memo[blank] = ([{} for _ in range(h)], [{} for _ in range(w)])
    row_memo, col_memo = tables
    row_sh = [4*(n-(r+1)*w) for r in range(h)]  # строка r - биты row_sh[r] .. row_sh[r] + 4w числа по строкам
    col_sh = [4*(n-(c+1)*h) for c in range(w)]
    row_mask, col_mask = (1 << 4*w) - 1, (1 << 4*h) - 1
    row_of, col_of = [q // w for q in range(n)], [q % w for q in range(n)]

    def row_cost(r, content):
        cost = row_memo[r][content] = vcost * _line_conflicts(content, w, blank, lambda v: v // w == r,
                                                               lambda v: v % w)
        return cost

    def col_cost(c, content):
        cost = col_memo[c][content] = hcost * _line_conflicts(content, h, blank, lambda v: v % w == c,
                                                               lambda v: v // w)
        return cost

    code = tcode = 0
    for q, v in enumerate(start):
        code |= v << shift[q]
        tcode |= v << tshift[q]
    h0 = sum(dist[v][q] for q, v in enumerate(start) if v != blank)
    h0 += sum(row_cost(r, (code >> row_sh[r]) & row_mask) for r in range(h))
    h0 += sum(col_cost(c, (tcode >> col_sh[c]) & col_mask) for c in range(w))
    if h0 >= bound:
        return None
    bits = 4*n
    mask = (1 << bits) - 1
    best = {code: 0}
    parent = {code: None}   # расположение -> (предыдущее, клетка свободной в нём)
    heap = [(((h0*bound + h0)*16 + start.index(blank) << bits | code) << bits) | tcode]
    while heap:
        node_limit -= 1
        if node_limit < 0:
            return False
        item = heapq.heappop(heap)
        tt = item & mask
        rest = item >> bits
        st = rest & mask
        rest >>= bits
        zq = rest & 15
        f, hh = divmod(rest >> 4, bound)
        g = f - hh
        if g > best[st]:
            continue
        if hh == 0:  # все фишки на местах goal, значит и свободная клетка
            path = [zq]
            link = parent[st]
            while link is not None:
                st, z = link
                path.append(z)
                link = parent[st]
            return path[::-1]
        rz, cz = row_of[zq], col_of[zq]
        sz, tz = shift[zq], tshift[zq]
        for jq, c in adj[zq]:
            ng = g + c
            sj, tj = shift[jq], tshift[jq]
            v = (st >> sj) & 15
            nt = st + ((v - blank) << sz) + ((blank - v) << sj)     # фишка v из jq в zq, свободная - в jq
            ntt = tt + ((v - blank) << tz) + ((blank - v) << tj)
            nh = hh - dist[v][jq] + dist[v][zq]
            # фишка v меняется местами со свободной клеткой, поэтому порядок фишек меняется только в одной
            # линии: при ходе по вертикали - в строке, где место v (если v входит в неё или выходит из неё),
            # по горизонтали - в таком же столбце
            if row_of[jq] != rz:
                r = row_of[v]
                if r == rz or r == row_of[jq]:
                    m, sh = row_memo[r], row_sh[r]
                    x, y = (st >> sh) & row_mask, (nt >> sh) & row_mask
                    a, b = m.get(x), m.get(y)
                    nh += (row_cost(r, y) if b is None else b) - (row_cost(r, x) if a is None else a)
            else:
                r = col_of[v]
                if r == cz or r == col_of[jq]:
                    m, sh = col_memo[r], col_sh[r]
                    x, y = (tt >> sh) & col_mask, (ntt >> sh) & col_mask
                    a, b = m.get(x), m.get(y)
                    nh += (col_cost(r, y) if b is None else b) - (col_cost(r, x) if a is None else a)
            nf = ng + nh
            if nf >= bound:
                continue
            if ng < best.get(nt, bound):
                best[nt] = ng
                parent[nt] = (st, zq)
                heapq.heappush(heap, (((nf*bound + nh)*16 + jq << bits | nt) << bits) | ntt)
    return None
