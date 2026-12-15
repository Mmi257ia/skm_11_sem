import json
import sys
from collections import defaultdict
from functools import partial
from math import pi
from pathlib import Path


# [N][L][processes][threads] -> (time, diff)
def get_content(results_path: Path):
    content = defaultdict(partial(defaultdict, partial(defaultdict, defaultdict)))
    for report in results_path.iterdir():
        with open(report, 'r') as f:
            data = json.load(f)
        entry = data
        # for entry in data:
        meas = entry['measurements']
        sum_time = sum(map(lambda x: x['time'], meas))
        max_diff = max(map(lambda x: x['diff'], meas))
        content[entry['N']][str(entry['L'])][entry.get('processes', 1)][entry.get('threads', 1)] = (sum_time, max_diff)
    return content

hybrid_path = Path(__file__).parent / 'mpi+openmp' / 'results'
mpi_path = Path(__file__).parent / 'mpi' / 'results'
hybrid_results = get_content(hybrid_path)
mpi_results = get_content(mpi_path)

for N in sorted(hybrid_results.keys()):
    for L in sorted(hybrid_results[N].keys()):
        for processes in sorted(hybrid_results[N][L].keys()):
            for threads in sorted(hybrid_results[N][L][processes].keys()):
                L_text = '$\\pi$' if abs(float(L) - pi) < 0.001 else f'{float(L):.1f}'
                time, diff = hybrid_results[N][L][processes][threads]
                if threads * processes == 1:
                    speedup = 1.0
                else:
                    speedup = hybrid_results[N][L][1][1][0] / time
                print(f'${N}^3$ & {L_text} & {processes} & {threads} & {time:.3f} & {speedup:.2f} & {diff:.3e} \\\\ \\hline')


# assisted-by deepseek
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

target_task_hybrid = hybrid_results[512]['3.141593']
target_task_mpi = mpi_results[512]['3.141593']
baseline = target_task_hybrid[1][1][0]

print(target_task_hybrid)
categories = ['1 узел', '2 узла', '3 узла']

data = [
    [baseline / target_task_mpi[48*nodes][1][0] for nodes in (1, 2, 3)],
    [baseline / target_task_hybrid[1*nodes][48][0] for nodes in (1, 2, 3)],
    [baseline / target_task_hybrid[2*nodes][24][0] for nodes in (1, 2, 3)],
]

fig, ax = plt.subplots(figsize=(8, 6))

ax.grouped_bar(data, tick_labels=categories, 
               colors=['#0077BB', '#EE7733', '#009988', '#CC3311'],
               labels=[
                   'MPI',
                   'Гибрид,\n1 процесс на узел',
                   'Гибрид,\n1 процесс на NUMA-регион',
               ])

ax.yaxis.set_major_locator(MultipleLocator(10))
ax.yaxis.set_minor_locator(MultipleLocator(5))
ax.set_axisbelow(True)
ax.grid(axis='y', alpha=0.6, color='gray')
ax.grid(which='minor', axis='y', alpha=0.4, color='gray')

ax.set_ylabel('Ускорение')
ax.set_title('Ускорение гибридной и MPI-версий при полной загруженности узлов')
ax.legend()
plt.tight_layout()
plt.show()
