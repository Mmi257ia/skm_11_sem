import json
import sys
from collections import defaultdict
from functools import partial
from math import pi
from pathlib import Path
from typing import Iterable


# [N][L][processes] -> (time, time_stages, diff)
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
            sum_time = sum(map(lambda x: x['time'], meas))
            sum_time_stages = [0, 0, 0, 0]
            max_diff = max(map(lambda x: x['diff'], meas))
            for layer in meas:
                time_stages = layer.get('time_stages', [0, 0, layer['time'], 0])
                for i in range(len(sum_time_stages)):
                    sum_time_stages[i] += time_stages[i]
            content[entry['N']][str(entry['L'])][entry.get('processes', SEQUENTIAL_PROCESSES)] = (sum_time, sum_time_stages, max_diff)
    return content

paths = [Path(__file__).parent / version / 'results' for version in ('cuda', 'seq')]
cuda_results = get_content(paths)

for N in sorted(cuda_results.keys()):
    for L in sorted(cuda_results[N].keys()):
        for processes in sorted(cuda_results[N][L].keys()):
            # if processes == 0:
            #     continue
            L_text = '$\\pi$' if abs(float(L) - pi) < 0.001 else f'{float(L):.1f}'
            time, time_stages, diff = cuda_results[N][L][processes]
            speedup = cuda_results[N][L][0][0] / time
            print(f'${N}^3$ & {L_text} & {processes if processes != 0 else 'посл.'} & {time:.3f} & {time_stages[0]:.3f} & '
                  f'{time_stages[1]:.3f} & {time_stages[2]:.3f} & {time_stages[3]:.3f} & {speedup:.2f} & {diff:.3e} \\\\ \\hline')


# # assisted-by deepseek
# import matplotlib.pyplot as plt
# from matplotlib.ticker import MultipleLocator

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
