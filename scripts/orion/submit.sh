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
expert_format=json_schema
expert_log="$log/$expert_format"
mkdir -p "$expert_log"
exec 9>"$log/submit.lock"
flock -n 9 || { echo "Another submission is in progress" >&2; exit 1; }
action=${1:?Specify prepare, start, r0, expert, r1, release, resume, retry, or collect}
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
    local opts=() job output="$log/%x-%j.out" ids="$log"
    if [[ $resources == gpu ]]; then
        local limit=18:00:00
        if [[ $method == base ]]; then limit=06:00:00; fi
        opts=(-p "${GPU_QUEUE:-testqueue,h200p}" -t "${GPU_TIME:-$limit}" --gres=gpu:1 -c "${GPU_CPUS:-16}")
    else
        local cores=8
        if [[ $method == expert ]]; then cores=4; fi
        opts=(-p "${CPU_QUEUE:-ioqueue}" -t "${CPU_TIME:-24:00:00}" -c "${CPU_CPUS:-$cores}")
    fi
    if [[ $method == expert ]]; then
        ids="$expert_log"
        output="$log/%x-%A_%a.out"
        opts+=(--array="${rounds}%${EXPERT_PARALLEL:-1}")
    elif [[ $method == expert_sft && -n $dependency ]]; then
        opts+=(--dependency="afterok:$dependency" --kill-on-invalid-dep=yes)
    fi
    if [[ $method == expert || $method == expert_sft ]]; then
        set -- "$expert_format" "$@"
    fi
    job=$(sbatch --parsable -A "$ACCOUNT" -N 1 -n 1 --chdir="$REPO" -J "rsi-$label" \
        -o "$output" "${opts[@]}" scripts/orion/job.sbatch "$method" "$target" "$@")
    job=${job%%;*}
    [[ $job =~ ^[0-9]+$ ]]
    printf '%s\t%s\t%s\t%s\t%s\n' "$job" "$target" "$method" "${opts[*]}" "$output" | tee -a "$log/jobs.tsv"
    echo "$job" > "$ids/$label.id"
}

expert_dependency() {
    local missing=() waiting=() n id job state rounds
    local -A active=()
    if [[ -v submitted[$bench] ]]; then
        dependency=${submitted[$bench]}
        return
    fi
    # Expand pending arrays. An array-wide afterok would also wait for failed siblings.
    if [[ -s $expert_log/$bench-expert.id ]]; then
        local queue
        queue=$(squeue -h -r -u "$USER" -o '%i %T')
        while read -r job state; do
            case "$state" in
                PENDING|RUNNING|CONFIGURING|COMPLETING|SUSPENDED|REQUEUED|RESIZING)
                    active[$job]=1 ;;
            esac
        done <<< "$queue"
    fi
    for n in 1 2 3; do
        if [[ $action == expert && -n ${EXPERT_ROUND:-} && $EXPERT_ROUND != "$n" ]]; then
            continue
        fi
        if [[ -s $expert_log/$bench-$n.ready && -s $(<"$expert_log/$bench-$n.ready") ]]; then
            continue
        fi
        id="$expert_log/$bench-expert-$n.id"
        if [[ -s $id ]]; then
            job=$(<"$id")
            if [[ -n ${active[$job]:-} ]]; then
                waiting+=("$job")
                continue
            fi
        fi
        missing+=("$n")
    done
    if (( ${#missing[@]} )); then
        rounds=$(IFS=,; echo "${missing[*]}")
        submit "$bench-expert" cpu expert "$bench"
        job=$(<"$expert_log/$bench-expert.id")
        for n in "${missing[@]}"; do
            echo "${job}_$n" > "$expert_log/$bench-expert-$n.id"
            waiting+=("${job}_$n")
        done
    fi
    dependency=$(IFS=:; echo "${waiting[*]}")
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
    r1)
        (( $# > 0 )) || exit 2
        # Only reuse the existing R1 collections. Never schedule paid collection retries here.
        for g in "$@"; do
            group "$g"
            ready="$expert_log/$bench-1.ready"
            [[ -s $ready && -s $(<"$ready") ]] || { echo "Missing R1 Expert collection: $bench" >&2; exit 1; }
        done
        queue=$(squeue -h -r -u "$USER" -o '%i %j')
        declare -A active=()
        while read -r id name; do
            [[ -n $id && -n $name ]] || continue
            active[$id]=1
            active[$name]=1
        done <<< "$queue"
        for g in "$@"; do
            for m in expert_sft static_teaching ours; do
                label="$g-$m"
                last=none
                if [[ -s $log/$label.id ]]; then last=$(<"$log/$label.id"); fi
                if [[ -n ${active[$last]:-} || -n ${active[rsi-$label]:-} ]]; then
                    echo "$label active; skipping"
                    continue
                fi
                previous="$log/rsi-$label-$last.out"
                if [[ -f $previous ]] && grep -Fxq 'R1 complete. R2 not started.' "$previous"; then
                    echo "$label R1 already complete; skipping"
                    continue
                fi
                case "$g-$m" in
                    *08-expert_sft) hours=2 ;;
                    *4-expert_sft|*08-static_teaching) hours=3 ;;
                    *4-static_teaching|*08-ours) hours=4 ;;
                    *4-ours) hours=6 ;;
                esac
                GPU_TIME=${GPU_TIME:-$hours:00:00} submit "$label" gpu "$m" "$g" --through-round 1 --resume-if-exists
                active[rsi-$label]=1
            done
        done ;;
    prepare)
        [[ $# == 0 || ${1:-} == download ]] || exit 2
        submit prepare cpu prepare "${1:-manifests}" ;;
    collect) submit collect cpu collect all ;;
    expert)
        (( $# > 0 )) || exit 2
        [[ ${EXPERT_ROUND:-} =~ ^[123]?$ ]] || { echo "Expected EXPERT_ROUND=1, 2 or 3" >&2; exit 2; }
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
