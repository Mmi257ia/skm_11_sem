function emit_script() {
    echo "source /polusfs/setenv/setup.SMPI"
    echo '#BSUB -n 1'
    echo '#BSUB -J "SEQ_'$2'_'$3'"'
    echo '#BSUB -W 0:30'  # Manually set as 1:00 for 1250 grids since 0:30 isnt enough
    echo '#BSUB -o '$1'/'$2'_'$3'.out'
    echo '#BSUB -e '$1'/'$2'_'$3'.err'
    echo '#BSUB -R "span[ptile=1]"'
    echo '#BSUB -m "polus-c2-ib polus-c3-ib polus-c4-ib"'
    echo "OMP_NUM_THREADS=1 ./main $2 $3 0.0001 22 json"
}

SCRIPTS_DIR=$1
RESULTS_DIR=$2
mkdir -p $SCRIPTS_DIR
mkdir -p $RESULTS_DIR
for N in 128 256 512 1024 1100; do
    for L in 1 pi; do
        FILE=$SCRIPTS_DIR'/sub_'$N'_'$L'.lsf'
        emit_script $RESULTS_DIR $N $L > $FILE
    done;
done
