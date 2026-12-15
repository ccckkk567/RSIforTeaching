#!/usr/bin/env bash
set +x
set -euo pipefail
umask 077
cd "${REPO:?Set REPO}"
source configs/local/runtime.sh
: "${ACCOUNT:?Set your assigned Orion account}"
export WORK REPO
unset AZURE_OPENAI_API_KEY TINKER_API_KEY
log="$WORK/logs/rsi-v1.2"
mkdir -p "$log"
exec 9>"$log/submit.lock"
flock -n 9 || { echo "Another submission is in progress" >&2; exit 1; }
action=${1:?Specify prepare, start, r0, expert, release, resume, retry, or collect}
shift

group() {
    case "$1" in
        alf08|alf4) bench=alfworld ;;
        app08|app4) bench=appworld ;;
        *) echo "Unknown group: $1" >&2; exit 2 ;;
    esac
}

submit() {
    local label=$1 resources=$2 method=$3 target=$4
    shift 4
    local opts=() job output="$log/%x-%j.out"
    if [[ $resources == gpu ]]; then
        local limit=18:00:00
        if [[ $method == base ]]; then limit=06:00:00; fi
        opts=(-p "${GPU_QUEUE:-testqueue,h200p}" -t "${GPU_TIME:-$limit}" --gres=gpu:1 -c "${GPU_CPUS:-16}")
    else
        opts=(-p "${CPU_QUEUE:-ioqueue}" -t "${CPU_TIME:-24:00:00}" -c "${CPU_CPUS:-8}")
    fi
    if [[ $method == expert ]]; then
        output="$log/%x-%A_%a.out"
        opts+=(--array="${rounds}%${EXPERT_PARALLEL:-3}")
    elif [[ $method == expert_sft && -n $dependency ]]; then
        opts+=(--dependency="afterok:$dependency" --kill-on-invalid-dep=yes)
    fi
    job=$(sbatch --parsable -A "$ACCOUNT" -N 1 -n 1 --chdir="$REPO" -J "rsi-$label" \
        -o "$output" "${opts[@]}" scripts/orion/job.sbatch "$method" "$target" "$@")
    job=${job%%;*}
    [[ $job =~ ^[0-9]+$ ]]
    printf '%s\t%s\t%s\t%s\t%s\n' "$job" "$target" "$method" "${opts[*]}" "$output" | tee -a "$log/jobs.tsv"
    echo "$job" > "$log/$label.id"
}

expert_dependency() {
    local missing=() n id="$log/$bench-expert.id"
    dependency=${submitted[$bench]:-}
    if [[ -n $dependency ]]; then return; fi
    for n in 1 2 3; do
        if [[ ! -s $log/$bench-$n.ready ]] || [[ ! -s $(<"$log/$bench-$n.ready") ]]; then
            missing+=("$n")
        fi
    done
    if (( ! ${#missing[@]} )); then return; fi
    if [[ -s $id ]]; then
        dependency=$(<"$id")
        local active
        active=$(squeue -h -j "$dependency" -o %A 2>/dev/null || sacct -Xn -j "$dependency" -o State -P)
        if [[ $active =~ ^[[:space:]]*[0-9] || $active == *RUNNING* || $active == *PENDING* || $active == *COMPLETING* ]]; then
            submitted[$bench]=$dependency
            echo "Reusing $bench Expert array $dependency"
            return
        fi
        dependency=
    fi
    rounds=$(IFS=,; echo "${missing[*]}")
    submit "$bench-expert" cpu expert "$bench"
    dependency=$(<"$id")
    submitted[$bench]=$dependency
}

launch() {
    local target=$1 method=$2
    shift 2
    group "$target"
    case "$method" in
        base|static_teaching|ours) ;;
        expert_sft) expert_dependency ;;
        *) echo "Invalid method: $method" >&2; exit 2 ;;
    esac
    submit "$target-$method" gpu "$method" "$target" "$@"
}

declare -A submitted=()
dependency=
case "$action" in
    prepare)
        [[ $# == 0 || ${1:-} == download ]] || exit 2
        submit prepare cpu prepare "${1:-manifests}" ;;
    collect) submit collect cpu collect all ;;
    expert)
        (( $# > 0 )) || exit 2
        for bench in "$@"; do
            [[ $bench == alfworld || $bench == appworld ]] || { echo "Expected alfworld or appworld" >&2; exit 2; }
        done
        for bench in "$@"; do expert_dependency; done ;;
    start|r0|release)
        (( $# > 0 )) || exit 2
        for g in "$@"; do group "$g"; done
        for g in "$@"; do
            methods=(base)
            if [[ $action == release ]]; then methods=(static_teaching ours expert_sft); fi
            for m in "${methods[@]}"; do
                if [[ -s $log/$g-$m.id ]]; then
                    echo "$g $m already submitted. Use resume or retry for a stopped job."
                    continue
                fi
                launch "$g" "$m"
            done
        done
        if [[ $action == start ]]; then
            for g in "$@"; do group "$g"; expert_dependency; done
        fi ;;
    resume|retry)
        args=()
        if [[ $action == resume ]]; then args+=(--resume); fi
        if [[ ${3:-} == --resume-training && $action == resume ]]; then args+=(--resume-training); fi
        launch "$1" "$2" "${args[@]}" ;;
    *) echo "Unknown submission action: $action" >&2; exit 2 ;;
esac
