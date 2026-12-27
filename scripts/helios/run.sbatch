#!/bin/bash
set -euo pipefail
set +x
export PYTHONPATH="$RSI_REPO/src${PYTHONPATH:+:$PYTHONPATH}"
umask 077
arm_control=${RSI_ARM_CONTROL:-${RSI_WEBSHOP_ARM:+$RSI_WEBSHOP_ARM/control}}
if [[ $arm_control ]]; then
    [[ $(uname -m) == aarch64 && -z ${SLURM_JOB_ID_HET_GROUP_1:-} && $SLURM_JOB_NUM_NODES == 1 ]]
    export PATH="$arm_control/bin:/net/slurm/releases/production.el9.aarch64/bin:/usr/local/bin:/usr/bin:/bin"
    export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    arm_tmp=$(mktemp -d "/tmp/rsi-arm-$SLURM_JOB_ID.XXXXXXXX")
    trap 'rm -rf -- "$arm_tmp"' EXIT
    if [[ ${RSI_APPWORLD_ARM:-} ]]; then
        tar -xzf "$RSI_APPWORLD_ARM" -C "$arm_tmp"
        export WORK="$arm_tmp" IMAGE="$RSI_ARM_SIF"
    else
        export JAVA_HOME=/net/software/aarch64/el9/Java/11.0.20
        export LD_LIBRARY_PATH="$JAVA_HOME/lib/server"
        [[ -x $RSI_WEBSHOP_ARM/control/bin/python && -x $RSI_WEBSHOP_ARM/3.10/bin/python ]]
        export WEBSHOP_PYTHON="$arm_tmp/python"
        {
            echo '#!/bin/bash'
            printf 'export PATH=%q NLTK_DATA=%q JAVA_TOOL_OPTIONS=-Xmx4g\n' \
                "$JAVA_HOME/bin:$RSI_WEBSHOP_ARM/3.10/bin:/usr/bin:/bin" "$WEBSHOP_ROOT/nltk_data"
            echo 'export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1'
            printf 'exec %q "$@"\n' "$RSI_WEBSHOP_ARM/3.10/bin/python"
        } > "$WEBSHOP_PYTHON"
        chmod 700 "$WEBSHOP_PYTHON"
    fi
else
    [[ $(uname -m) == x86_64 ]] || { echo 'Expected x86_64 CPU component' >&2; exit 1; }
    source "$RSI_REPO/scripts/helios/cpu-modules.sh"
    source "$RSI_CPU_VENV/bin/activate"
fi
export PATH="$RSI_REPO/scripts/helios/bin:$PATH"
if [[ -n ${RSI_CREDENTIALS_FILE:-} ]]; then
    set -a
    source "$RSI_CREDENTIALS_FILE"
    set +a
fi
# Prevent inherited env passthrough or bind requests from expanding task-container access.
for var in ${!APPTAINERENV_@} ${!SINGULARITYENV_@} APPTAINER_BIND APPTAINER_BINDPATH SINGULARITY_BIND SINGULARITY_BINDPATH; do
    unset "$var"
done
if [[ $1 == collect-expert && ${RSI_WEBSHOP_ARM:-} ]]; then
    [[ ${@: -2:1} == --round && ${!#} =~ ^[1-9]$ ]]
    expert=$(python -m rsiforteaching.cli expert-path "${@:2:$#-3}" --method expert_sft)
    printf -v collection '%s/round_%03d' "$expert" "${!#}"
    mkdir -p "$collection"
    exec 8>"$collection/.helios.lock"
    flock -n 8 || exit 1
    [[ ! -f "$collection/collection.json" ]] || exit 0
    export PYTHONPATH="$PYTHONPATH:$WEBSHOP_ROOT/upstream"
    python -u -m rsiforteaching.cli "$@"
    exit 0
fi
fields=$(python "$RSI_REPO/scripts/helios/job-config.py" "$@")
mapfile -t job <<< "$fields"
if [[ ${job[6]} == harbor ]]; then
    export RSI_HARBOR_WHEELHOUSE="$RSI_DATA/runtime-assets/harbor-wheelhouse"
    case $1 in
        run|teach|evaluate)
            [[ -r "$RSI_HARBOR_WHEELHOUSE/requirements.txt" ]] || {
                echo "Prepare the Harbor wheelhouse at $RSI_HARBOR_WHEELHOUSE before submitting" >&2
                exit 1
            } ;;
    esac
fi
export RSI_RUN_ROOT=${job[0]} RSI_OUTPUT_ROOT=${job[1]} RSI_INFERENCE_GPUS=${job[2]} RSI_TRAINING_GPUS=${job[3]}
export RSI_SLIME=${job[4]} RSI_MODEL=${job[5]} RSI_RUNNER=${job[6]}
if [[ $1 == evaluate-round ]]; then
    # Resolve the actual checkpoint only after the training job succeeds.
    while [[ $1 != -- ]]; do shift; done
    shift
    set -- evaluate --source-run "$RSI_RUN_ROOT" "$@"
    unset RSI_PREDECESSOR
fi
if [[ $arm_control ]]; then
    if [[ ${RSI_APPWORLD_ARM:-} ]]; then
        [[ $RSI_RUNNER == appworld ]]
    else
        [[ $RSI_RUNNER == webshop && ( $1 == run || $1 == evaluate || $1 == ablate ) ]]
    fi
    export RSI_GPU_COMPONENT=$SLURM_JOB_ID
    nodes=127.0.0.1
    if [[ $1 == run && -f $RSI_RUN_ROOT/state.json ]]; then set -- "$@" --resume-if-exists; fi
else
    export RSI_GPU_COMPONENT=${SLURM_JOB_ID_HET_GROUP_1:?Missing GPU component job ID}
    nodes=$(scontrol show hostnames "${SLURM_JOB_NODELIST_HET_GROUP_1:?Missing GPU component nodes}")
fi
[[ $RSI_GPU_COMPONENT =~ ^[0-9]+$ ]] || { echo 'Invalid GPU component ID' >&2; exit 1; }
[[ -n $nodes && $nodes != *$'\n'* ]] || { echo 'Expected exactly one GPU node' >&2; exit 1; }
if [[ $arm_control ]]; then
    student_port=$(python -c 'import socket
with socket.socket() as sock:
    sock.bind(("0.0.0.0", 0))
    print(sock.getsockname()[1])')
else
    student_port=$(python -c 'import secrets; print(20000 + secrets.randbelow(30000))')
fi
export RSI_STUDENT_API_URL="http://$nodes:$student_port/v1"
RSI_STUDENT_API_KEY=$(python -c 'import secrets; print(secrets.token_hex(32))')
export RSI_STUDENT_API_KEY
case $1 in
    evaluate|check) attempts="$RSI_DATA/logs/helios/attempts" ;;
    *)
        mkdir -p -- "$RSI_RUN_ROOT"
        exec 8>"$RSI_RUN_ROOT/.helios.lock"
        flock -n 8 || { echo "Another workflow owns $RSI_RUN_ROOT" >&2; exit 1; }
        attempts="$RSI_RUN_ROOT/logs/attempts"
        ;;
esac
if [[ -n ${RSI_PREDECESSOR:-} ]]; then
    # afterany also releases successors after TIMEOUT. Do not retry a failed experiment.
    records=$(sacct -X -n -P -j "$RSI_PREDECESSOR" -o JobID,State)
    status=$(awk -F'|' -v j="$RSI_PREDECESSOR" '$1==j || $1==j"+0" {print $2;exit}' <<< "$records")
    case $status in
        TIMEOUT|COMPLETED) ;;
        *) echo "No resume after predecessor $RSI_PREDECESSOR state '${status:-unknown}'" >&2; exit 1 ;;
    esac
    stage=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["stage"])' "$RSI_RUN_ROOT/state.json")
    if [[ $stage == done ]]; then echo "Pilot already complete"; exit 0; fi
    set -- "$@" --resume
    if [[ $stage == train && -f $RSI_RUN_ROOT/checkpoints/round_001/megatron/latest_checkpointed_iteration.txt &&
          ! -f $RSI_RUN_ROOT/checkpoints/round_001/checkpoint.json ]]; then
        set -- "$@" --resume-training
    fi
fi
mkdir -p -- "$attempts" "$RSI_OUTPUT_ROOT"
RSI_ATTEMPT=$(mktemp -d "$attempts/$SLURM_JOB_ID.XXXXXXXX")
export RSI_ATTEMPT
RSI_CODE_REVISION=$(git -C "$RSI_REPO" rev-parse HEAD)
export RSI_CODE_REVISION
export TMPDIR="$RSI_ATTEMPT/cpu-tmp"
mkdir -p -- "$TMPDIR"
printf 'CPU %s, GPU component %s on %s, attempt %s\n' "$(hostname)" "$RSI_GPU_COMPONENT" "$nodes" "$RSI_ATTEMPT"
if [[ ${job[6]} == harbor ]]; then
    RSI_SANDBOX_ROOT=$(mktemp -d "/tmp/rsi-harbor-$SLURM_JOB_ID.XXXXXXXX")
    export RSI_SANDBOX_ROOT
    export APPTAINER_TMPDIR="$RSI_SANDBOX_ROOT/build-tmp"
    mkdir -- "$APPTAINER_TMPDIR"
fi
local_shop=
cleanup() {
    local rc=$?
    trap - EXIT
    bash "$RSI_REPO/scripts/helios/gpu-python.sh" cleanup || { (( rc != 0 )) || rc=1; }
    if [[ ${job[6]} == harbor ]]; then
        rm -rf -- "$RSI_SANDBOX_ROOT" || { (( rc != 0 )) || rc=1; }
    fi
    if [[ -n $local_shop ]]; then
        rm -rf -- "$local_shop" || { (( rc != 0 )) || rc=1; }
    fi
    if [[ $arm_control ]]; then rm -rf -- "$arm_tmp"; fi
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
if [[ $RSI_RUNNER == webshop && $1 != train && $1 != export-sft && $1 != ablate ]]; then
    upstream="$WEBSHOP_ROOT/upstream"
    local_shop=$(mktemp -d "/tmp/rsi-ws-$SLURM_JOB_ID.XXXXXXXX")
    mkdir "$local_shop/search_engine"
    cp -r "$upstream/web_agent_site" "$local_shop/"
    ln -s "$upstream/data" "$local_shop/data"
    cp -r "$upstream/search_engine/indexes" "$local_shop/search_engine/"
    export PYTHONPATH="$local_shop:$PYTHONPATH"
fi
if [[ $1 == rewrite-sft ]]; then
    [[ $RSI_RUNNER == appworld && -n $arm_control ]]
    while [[ $1 != -- ]]; do shift; done
    shift
    python -u "$RSI_REPO/scripts/orion/appworld_rewrite_sft.py" "$@"
elif [[ $1 == ablate ]]; then
    shift
    if [[ $RSI_RUNNER == appworld ]]; then
        python -u -m rsiforteaching.workflows.appworld_sampling_pilot "$@"
    else
        python -u -m rsiforteaching.workflows.webshop_ablation "$@"
    fi
elif [[ $1 == check ]]; then
    while [[ $1 != -- ]]; do shift; done
    shift
    "$@"
else
    python -u -m rsiforteaching.cli "$@"
fi
