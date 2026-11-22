function emit_script() {
    echo '#!/bin/sh'
    # echo '#SBATCH --threads-per-core=1'
    # echo '#SBATCH --cpu-bind=cores'
    # echo '#SBATCH -p high'
    # echo '#SBATCH -o output.txt'
    # echo '#SBATCH -e error.txt':
    echo "OMP_PLACES=cores OMP_PROC_BIND=spread OMP_NUM_THREADS=$4 srun -N 1 --ntasks-per-node=1 --cpus-per-task=96 --cpu-bind=cores --exclusive -p high -o ${1}/${2}_${3}_${4}.out -e ${1}/${2}_${3}_${4}.err ./main $2 $3 0.001 22 json";
}

SCRIPTS_DIR=$1
RESULTS_DIR=$2
mkdir -p $SCRIPTS_DIR
mkdir -p $RESULTS_DIR
for N in 128 256 512; do
    for L in 1 pi; do
        for THREADS in 1 4 8 16 32 48; do
            FILE=$SCRIPTS_DIR'/sub_'$N'_'$L'_'$THREADS
            emit_script $RESULTS_DIR $N $L $THREADS > $FILE
        done
    done;
done
