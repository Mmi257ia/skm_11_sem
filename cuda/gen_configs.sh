function emit_script() {
    echo "source /polusfs/setenv/setup.SMPI"
    echo '#BSUB -n '$4
    echo '#BSUB -J "CUDA_'$2'_'$3'_'$4'"'
    echo '#BSUB -W 0:30'
    echo '#BSUB -o '$1'/'$2'_'$3'_'$4'.out'
    echo '#BSUB -e '$1'/'$2'_'$3'_'$4'.err'
    echo '#BSUB -R "span[ptile='$5'] affinity[numa(1):cpubind=core:membind=localonly]"'
    echo '#BSUB -gpu "num='$5':mode=exclusive_process"'
    echo '#BSUB -m "polus-c2-ib polus-c3-ib polus-c4-ib"'
    echo "mpiexec -n $4 ./main $2 $3 0.0001 22 json"
}

SCRIPTS_DIR=$1
RESULTS_DIR=$2
mkdir -p $SCRIPTS_DIR
mkdir -p $RESULTS_DIR
for N in 128 256 512 1024 1250; do
    for L in 1 pi; do
        while read -r PROCS GPUS; do  # GPUs: per node; nodes = procs / gpus
            FILE=$SCRIPTS_DIR'/sub_'$N'_'$L'_'$PROCS'_'$GPUS'.lsf'
            emit_script $RESULTS_DIR $N $L $PROCS $GPUS > $FILE
        done << EOF
1 1
2 2
4 2
EOF
    done;
done
