function emit_script() {
    echo 'source /polusfs/setenv/setup.SMPI'
    echo '#BSUB -J "OMP_'$2'_'$3'"'
    echo '#BSUB -W 0:15'
    echo '#BSUB -o '$1'/'$2'_'$3'.json'
    echo '#BSUB -e '$1'/'$2'_'$3'.err'
    echo '#BSUB -R "affinity[core(20)]"'
    echo '#BSUB -m "polus-c3-ib polus-c4-ib"'
    for NUM_THREADS in 1 2 4 8 16 20 40; do
        echo "OMP_NUM_THREADS=$NUM_THREADS /polusfs/lsf/openmp/launchOpenMP.py ./main $2 $3 0.001 22 json";
    done
}

SCRIPTS_DIR=$1
RESULTS_DIR=$2
mkdir -p $SCRIPTS_DIR
mkdir -p $RESULTS_DIR
for N in 128 256 512; do
    for L in 1 pi; do
        FILE=$SCRIPTS_DIR'/sub_'$N'_'$L'.lsf'
        emit_script $RESULTS_DIR $N $L > $FILE
    done;
done
