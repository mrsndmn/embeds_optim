set -x
set -e

# Make sure env vars ENV_PREFIX and WORKDIR are set
if [ -z "$ENV_PREFIX" ]; then
    echo "ENV_PREFIX is not set. It must be set in job environment config while job launch"
    exit 1
fi
if [ -z "$WORKDIR" ]; then
    echo "WORKDIR is not set. It must be set in job environment config while job launch"
    exit 1
fi

echo "ENV_PREFIX=$ENV_PREFIX"
echo "WORKDIR=$WORKDIR"

# Добавим в PATH префикс окружения
PATH=$ENV_PREFIX:$PATH

# Джобы запускаются под управлением MPI
# Поэтому нам нужно получить имя мастер-ноды
# Чтобы сохранить его в переменные окружения,
# с которыми работает DDP
MASTER_HOST_PREFIX=$(perl -E "my \$x = '$PMIX_HOSTNAME'; \$x =~ s/-\w+-\d+$//; print \$x ")
MASTER_HOST=$(perl -E "my \$x = '$PMIX_HOSTNAME'; \$x =~ s/-\w+-\d+$/-mpimaster-0/; print \$x ")

MASTER_HOST_FULL="$MASTER_HOST.$MASTER_HOST_PREFIX"
echo "MASTER_HOST_FULL $MASTER_HOST_FULL"
echo "MASTER_HOST_PREFIX $MASTER_HOST_PREFIX"

JOBS_TMP_PROC="/workspace-SR004.nfs2/d.tarasov/jobs_tmp_proc/$MASTER_HOST"
echo "JOBS_TMP_PROC $JOBS_TMP_PROC"
mkdir -p $JOBS_TMP_PROC

# Сохраняем в переменные окружения,
# с которыми работает DDP
export MASTER_ADDR=$MASTER_HOST_FULL
export MASTER_PORT=12345
export WORLD_SIZE=${OMPI_COMM_WORLD_SIZE:-1}
export RANK=${OMPI_COMM_WORLD_RANK:-0}
export MASTER_HOST_PREFIX=$MASTER_HOST_PREFIX

NUM_GPUS=$(nvidia-smi -L | nvidia-smi -L | grep -c "GPU")

echo "NUM_GPUS $NUM_GPUS"
echo "WORLD_SIZE $WORLD_SIZE"
echo "RANK $RANK"
echo "MASTER_ADDR $MASTER_ADDR"

cd $WORKDIR


if [ "$USE_FSDP" == "1" ]; then
    echo "Using FSDP"
    ACCELERATE_CONFIG_FILE=./configs/accelerate/multinode-template-fsdp.yaml
else
    ACCELERATE_CONFIG_FILE=./configs/accelerate/multinode-template.yaml
fi

echo "ARGS: $@"

# Disable trace and errexit before launching to avoid spurious errors during cleanup
# The "set -e" causes NFS "Stale file handle" errors during shell cleanup to fail the job
# even though training completed successfully
set +x
set +e

exec ${ENV_PREFIX}/python ${ENV_PREFIX}/accelerate launch \
    --config_file $ACCELERATE_CONFIG_FILE \
    --machine_rank ${RANK:-0} \
    --num_processes $((${NUM_GPUS:-1} * ${WORLD_SIZE:-1})) \
    --num_machines $WORLD_SIZE \
    --main_process_ip $MASTER_ADDR \
    --main_process_port $MASTER_PORT \
    $@
