function emit_script() {
    echo '#!/bin/sh'
    echo '#SBATCH -p high'
    # echo '#SBATCH -o output.txt'
    # echo '#SBATCH -e error.txt'
    echo "#SBATCH --nodes=$4"
    echo "#SBATCH --ntasks-per-node=$5" # MPI processes per node
    echo "#SBATCH --cpus-per-task=$6" # threads per MPI process
    echo "#SBATCH --threads-per-core=1" # to avoid hyperthreading
    echo "#SBATCH --hint=nomultithread" # to avoid hyperthreading too
    echo 'export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK'
    echo "export OMP_PROC_BIND=spread"
    echo "export OMP_PLACES=cores"
    echo "srun --cpu-bind=cores --exclusive -o ${1}/${2}_${3}_${4}_${5}_${6}.out -e ${1}/${2}_${3}_${4}_${5}_${6}.err ./main $2 $3 0.001 22 json";
}

SCRIPTS_DIR=$1
RESULTS_DIR=$2
mkdir -p $SCRIPTS_DIR
mkdir -p $RESULTS_DIR
for N in 128 256 512; do
    for L in 1 pi; do
        while read -r NODES PROCS THREADS; do
            FILE=$SCRIPTS_DIR'/sub_'$N'_'$L'_'$NODES'_'$PROCS'_'$THREADS
            emit_script $RESULTS_DIR $N $L $NODES $PROCS $THREADS > $FILE
        done << EOF
1 1 4
1 2 4
1 4 4
1 8 4
1 12 4
1 1 48
1 2 24
2 1 48
2 2 24
3 1 48
3 2 24
EOF
    done;
done

# srun --cpu-bind=cores bash -c 'echo "Node: $(hostname), Rank: $SLURM_PROCID, CPUs: $(grep Cpus_allowed_list /proc/self/status | awk "{print \$2}")"' | sort -k4,4n
