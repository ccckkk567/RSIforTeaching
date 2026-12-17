#!/usr/bin/env bash
set +x
set -euo pipefail
umask 077
cd "${REPO:?Set REPO}"
source configs/local/runtime.sh
unset AZURE_OPENAI_API_KEY TINKER_API_KEY OPENAI_API_KEY
export REPO WORK
log="$WORK/logs/rsi-sft-study"
mkdir -p "$log/locks"
exec 9>"$log/locks/submit"
flock -n 9 || { echo "Submission in progress" >&2; exit 1; }

submit() {
    local label=$1 action=$2 point=$3 limit=$4 output="$log/%x-%j.out"
    local opts=() id
    case "$action" in
        prepare|collect)
            opts=(-p "${CPU_QUEUE:-ioqueue}" -c "${CPU_CPUS:-8}" -t "${CPU_TIME:-$limit}") ;;
        *)
            opts=(-p "${GPU_QUEUE:-testqueue,h200p}" --gres=gpu:1 -c "${GPU_CPUS:-16}" -t "${GPU_TIME:-$limit}") ;;
    esac
    if [[ $action == array ]]; then
        opts+=(--array="0-$((point-1))${A_PARALLEL:+%$A_PARALLEL}")
        output="$log/%x-%A_%a.out"
    fi
    if [[ -n ${dependency:-} ]]; then
        opts+=(--dependency="afterok:$dependency" --kill-on-invalid-dep=yes)
    fi
    id=$(sbatch --parsable -A "${ACCOUNT:?}" -N 1 -n 1 --chdir="$REPO" -J "sft-$label" \
        -o "$output" "${opts[@]}" scripts/orion/sft_study.sbatch "$action" "$point")
    job=${id%%;*}
    [[ $job =~ ^[0-9]+$ ]]
    printf '%s\t%s\t%s\t%s\t%s\n' "$job" "$action" "$point" "${opts[*]}" "$output" | tee -a "$log/jobs.tsv"
}

dependency=
case "${1:-}" in
    run)
        last=${LAST_ROUND:-auto}
        if [[ $last == auto ]]; then
            last=0
            for d in 1 2 3; do
                printf -v source_path '%s/outputs/rsi-v1.2/_expert/appworld/json_schema/seed-42/round_%03d/collection.json' "$WORK" "$d"
                [[ -s $source_path ]] || break
                last=$((3*d))
            done
        fi
        [[ $last =~ ^(3|6|9)$ ]] || { echo "No D1 collection or invalid LAST_ROUND" >&2; exit 2; }
        [[ -z ${A_PARALLEL:-} || $A_PARALLEL =~ ^[1-9][0-9]*$ ]] || exit 2
        submit legacy legacy "$last" "${LEGACY_TIME:-03:00:00}"
        submit prepare prepare "$last" 00:30:00
        dependency=$job
        submit A array "$last" "${A_TIME:-02:00:00}"
        for ((i=0; i<last; i++)); do
            printf '%s_%d\tA%d\tR%02d\t%s/sft-A-%s_%d.out\n' "$job" "$i" "$((i%3+1))" "$((i/3*3+3))" \
                "$log" "$job" "$i" | tee -a "$log/jobs.tsv"
        done
        submit B1 B1 "$last" "${B_TIME:-05:00:00}" ;;
    legacy) submit legacy legacy 9 "${LEGACY_TIME:-03:00:00}" ;;
    retry)
        if [[ ${2:-} == B1 && $# == 2 ]]; then
            submit B1 B1 9 "${B_TIME:-05:00:00}"
        elif [[ ${2:-} =~ ^A[123]$ && ${3:-} =~ ^[369]$ && $# == 3 ]]; then
            submit "$2-R0$3" "$2" "$3" "${A_TIME:-02:00:00}"
        else
            echo "retry A1|A2|A3 3|6|9 or retry B1" >&2; exit 2
        fi ;;
    collect) submit collect collect 9 00:15:00 ;;
    *) echo "Use run, legacy, retry or collect" >&2; exit 2 ;;
esac
echo "Results: $WORK/outputs/rsi-sft-study/appworld/qwen3.5-4B/seed-42/results"
