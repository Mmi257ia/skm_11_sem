function emit_script() {
    echo '#!/bin/sh'
    # echo '#SBATCH --threads-per-core=1'
    # echo '#SBATCH --cpu-bind=cores'
    # echo '#SBATCH -p high'
    # echo '#SBATCH -o output.txt'
    # echo '#SBATCH -e error.txt':
    echo "OMP_NUM_THREADS=1 srun -N $4 --ntasks-per-node=$5 --threads-per-core=1 --cpu-bind=cores -p high --exclusive -o ${1}/${2}_${3}_${4}_${5}.out -e ${1}/${2}_${3}_${4}_${5}.err ./main $2 $3 0.001 22 json";
}

SCRIPTS_DIR=$1
RESULTS_DIR=$2
mkdir -p $SCRIPTS_DIR
mkdir -p $RESULTS_DIR
for N in 128 256 512; do
    for L in 1 pi; do
        for COMBO in 1,1 1,4 1,8 1,16 1,32 1,48 2,48 3,48; do
            NODES="${COMBO%,*}"
            PROCS="${COMBO#*,}"
            if [ "$PROCS" -eq 1 ] || [ "$N" -le 128 ] || [ "$PROCS" -ge 32 ]; then
                FILE=$SCRIPTS_DIR'/sub_'$N'_'$L'_'$NODES'_'$PROCS
                emit_script $RESULTS_DIR $N $L $NODES $PROCS > $FILE
            fi
        done
    done;
done
