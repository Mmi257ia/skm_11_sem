import json
import sys
from collections import defaultdict
from functools import partial
from math import pi
from pathlib import Path
from typing import Iterable


# [N][L][processes] -> (time, stages_time, init_time, finalize_time, diff)
SEQUENTIAL_PROCESSES = 0
def get_content(results_paths: Iterable[Path]):
    content = defaultdict(partial(defaultdict, defaultdict))
    for path in results_paths:
        for report in path.iterdir():
            with open(report, 'r') as f:
                data = json.load(f)
            entry = data
            # for entry in data:
            meas = entry['measurements']
            init_time = entry.get('init_time', 0)
            finalize_time = entry.get('finalize_time', 0)
            sum_time = sum(map(lambda x: x['time'], meas)) + init_time + finalize_time
            sum_stages_time = [0, 0, 0, 0]
            max_diff = max(map(lambda x: x['diff'], meas))
            for layer in meas:
                stages_time = layer.get('stages_time', [0, 0, layer['time'], 0])
                for i in range(len(sum_stages_time)):
                    sum_stages_time[i] += stages_time[i]
            content[entry['N']][str(entry['L'])][entry.get('processes', SEQUENTIAL_PROCESSES)] = \
                (sum_time, sum_stages_time, init_time, finalize_time, max_diff)
    return content

paths = [Path(__file__).parent / version / 'results' for version in ('cuda', 'seq')]
cuda_results = get_content(paths)

for N in sorted(cuda_results):
    for L in sorted(cuda_results[N]):
        for processes in sorted(cuda_results[N][L]):
            # if processes == 0:
            #     continue
            L_text = '$\\pi$' if abs(float(L) - pi) < 0.001 else f'{float(L):.1f}'
            time, time_stages, init_time, finalize_time, diff = cuda_results[N][L][processes]
            speedup = cuda_results[N][L][0][0] / time
            format_stage = lambda x: f'{x:.3f}' if x != 0 else '--'
            print(f'${N}^3$ & {L_text} & {processes if processes != 0 else 'посл.'} & {time:.3f} & {format_stage(init_time)}'
                  f' & {format_stage(time_stages[0])} & {format_stage(time_stages[1])} & {format_stage(time_stages[2])}'
                  f' & {format_stage(time_stages[3])} & {format_stage(finalize_time)} & {speedup:.2f} & {diff:.3e} \\\\ \\hline')


# assisted-by deepseek
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np

x = sorted(cuda_results)
speedup_1 = [cuda_results[N]['1.0'][0][0] / cuda_results[N]['1.0'][1][0] for N in x]
speedup_2 = [cuda_results[N]['1.0'][0][0] / cuda_results[N]['1.0'][2][0] for N in x]
speedup_4 = [cuda_results[N]['1.0'][0][0] / cuda_results[N]['1.0'][4][0] for N in x]

fig, ax = plt.subplots(figsize=(10, 6))
ax.grid()
ax.set_xticks(x)
ax.plot(x, speedup_1, label='1 GPU')
ax.plot(x, speedup_2, label='2 GPU')
ax.plot(x, speedup_4, label=r'$2 \times 2$ GPU')
ax.set_xlabel('Размер сетки ($N$)')
ax.set_ylabel('Ускорение')
ax.legend()
plt.show()

groups = x
series = ['1 GPU', '2 GPU', '4 GPU']
parts  = ['Инициализация', 'Обмен', r'Хост $\rightarrow$ устройство', 'Вычисления', r'Устройство $\rightarrow$ хост', 'Завершение']

# data[series][part] = [value of group 1, group 2, group 3, ...]
data = {
    f'{ngpu} GPU': [
        [cuda_results[N]['1.0'][ngpu][2] for N in x],
        *([cuda_results[N]['1.0'][ngpu][1][i] for N in x] for i in range(4)),
        [cuda_results[N]['1.0'][ngpu][3] for N in x],
    ] for ngpu in (1, 2, 4)
}

n_groups = len(groups)
n_series = len(series)
n_parts  = len(parts)

x = np.arange(n_groups)
width = 0.8 / n_series
part_colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3', '#937860']  # parts colors

fig, ax = plt.subplots(figsize=(10, 6))
ax.set_axisbelow(True)
ax.yaxis.set_major_locator(MultipleLocator(5))
ax.yaxis.set_minor_locator(MultipleLocator(1))
ax.grid(axis='y', alpha=0.6, color='gray')
ax.grid(which='minor', axis='y', alpha=0.4, color='gray')

for s_idx, s in enumerate(series):
    offset = (s_idx - (n_series - 1) / 2) * width
    bottom = np.zeros(n_groups)

    for p_idx, p in enumerate(parts):
        vals = np.asarray(data[s][p_idx])
        ax.bar(x + offset, vals, width,
               bottom=bottom,
               color=part_colors[p_idx],
               edgecolor='white', linewidth=0.2,
               label=p if s_idx == 0 else None)  # legend only once
        bottom += vals

ax.set_xticks(x)
ax.set_xticklabels(groups)
ax.set_ylabel('Время, сек.')
ax.set_title('Поэтапное распределение времени выполнения программ на GPU')

ax.legend(title='Этапы', loc='upper left')

# Labels for groups
for s_idx, s in enumerate(series):
    offset = (s_idx - (n_series - 1) / 2) * width
    for g_idx in range(n_groups):
        ax.text(g_idx + offset, -0.2, s, ha='center', va='top', fontsize=12, color='gray')

ax.set_ylim(bottom=0)
plt.tight_layout()
plt.show()


# target_task_hybrid = hybrid_results[512]['3.141593']
# target_task_mpi = mpi_results[512]['3.141593']
# baseline = target_task_hybrid[1][1][0]

# print(target_task_hybrid)
# categories = ['1 узел', '2 узла', '3 узла']

# data = [
#     [baseline / target_task_mpi[48*nodes][1][0] for nodes in (1, 2, 3)],
#     [baseline / target_task_hybrid[1*nodes][48][0] for nodes in (1, 2, 3)],
#     [baseline / target_task_hybrid[2*nodes][24][0] for nodes in (1, 2, 3)],
# ]

# fig, ax = plt.subplots(figsize=(8, 6))

# ax.grouped_bar(data, tick_labels=categories, 
#                colors=['#0077BB', '#EE7733', '#009988', '#CC3311'],
#                labels=[
#                    'MPI',
#                    'Гибрид,\n1 процесс на узел',
#                    'Гибрид,\n1 процесс на NUMA-регион',
#                ])

# ax.yaxis.set_major_locator(MultipleLocator(10))
# ax.yaxis.set_minor_locator(MultipleLocator(5))
# ax.set_axisbelow(True)
# ax.grid(axis='y', alpha=0.6, color='gray')
# ax.grid(which='minor', axis='y', alpha=0.4, color='gray')

# ax.set_ylabel('Ускорение')
# ax.set_title('Ускорение гибридной и MPI-версий при полной загруженности узлов')
# ax.legend()
# plt.tight_layout()
# plt.show()
