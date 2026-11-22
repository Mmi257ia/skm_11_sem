import json
import sys
from collections import defaultdict
from functools import partial
from math import pi
from pathlib import Path

# [N][L][threads] -> (time, diff)
content = defaultdict(partial(defaultdict, defaultdict))

version = sys.argv[1]
results_path = Path(__file__).parent / version / sys.argv[2]
threads_or_processes = {'openmp': 'threads', 'mpi': 'processes'}[version]
for report in results_path.iterdir():
    with open(report, 'r') as f:
        data = json.load(f)
    entry = data
    # for entry in data:
    meas = entry['measurements']
    sum_time = sum(map(lambda x: x['time'], meas))
    max_diff = max(map(lambda x: x['diff'], meas))
    content[entry['N']][str(entry['L'])][entry[threads_or_processes]] = (sum_time, max_diff)

for N in sorted(content.keys()):
    for L in sorted(content[N].keys()):
        for threads_or_processes in sorted(content[N][L].keys()):
            L_text = '$\\pi$' if abs(float(L) - pi) < 0.001 else f'{float(L):.1f}'
            time, diff = content[N][L][threads_or_processes]
            if threads_or_processes == 1:
                speedup = 1.0
            else:
                speedup = content[N][L][1][0] / time
            print(f'${N}^3$ & {L_text} & {threads_or_processes} & {time:.3f} & {speedup:.2f} & {diff:.3e} \\\\ \\hline')
