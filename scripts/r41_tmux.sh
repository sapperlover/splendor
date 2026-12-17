#!/usr/bin/env bash
# Single-GPU R41 job queue. Each invocation owns one detached tmux session.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
session=splendor-r41
logs="$root/runtime/r41_tmux"

usage() {
    cat <<'HELP'
scripts/r41_tmux.sh [--dry-run] p1 | p0 | p0-six | both
  p1       Train through 12000 steps, screen the three priority pairs.
  p0       Check inputs, evaluate R41, run A/B/C through round 1.
  p0-six   Continue A/B/C through round 6, then run joint.
  both     Run p1 then p0, stopping on the first failure.
scripts/r41_tmux.sh p3 | p31 | p32 | p33
  p33      Relabel, train and evaluate B/C/D on the frozen P0-B first round.
  p3       Probe all methods, then run the two selected arenas.
  p31      Fixed-root diagnostics only.
  p32      Arena only, using the completed probe.
scripts/r41_tmux.sh p0|p1|p3 --stage STAGE [original Python options ...]
scripts/r41_tmux.sh status | logs | attach
HELP
}

run_stage() {
    local script="scripts/run_r41_$1.py"
    shift
    printf '+ python -u %q' "$script"
    printf ' %q' "$@"
    printf '\n'
    if [[ $preview == no ]]; then
        python -u "$script" "$@"
    fi
}

queue() {
    local job=$1 arm rounds
    shift
    if (( $# )); then
        run_stage "$job" "$@"
        return
    fi
    if [[ $job == p33 ]]; then
        for arm in B C D; do run_stage p33 --arm "$arm"; done
        return 0
    fi
    if [[ $job == p3 || $job == p31 || $job == p32 ]]; then
        if [[ $job != p32 ]]; then run_stage p3 --stage probe; fi
        if [[ $job != p31 ]]; then run_stage p3 --stage arena; fi
        return 0
    fi
    if [[ $job == p1 || $job == both ]]; then
        run_stage p1 --stage train --until 12000
        run_stage p1 --stage screen --panel priority
    fi
    if [[ $job != p1 ]]; then
        if [[ $job == p0-six ]]; then
            rounds=6
        else
            rounds=1
            run_stage p0 --stage prepare --check
            run_stage p0 --stage initial
        fi
        for arm in A B C; do
            run_stage p0 --stage train --arm "$arm" --rounds "$rounds"
        done
        if (( rounds == 6 )); then
            run_stage p0 --stage joint
        fi
    fi
}

preview=no
if [[ ${1-} == --worker ]]; then
    job_dir=$2
    conda_root=$3
    shift 3
    finish() {
        local rc=$?
        printf '%s\n' "$rc" > "$job_dir/exit_code"
        printf '[%s] exit=%s\n' "$(date -Is)" "$rc" | tee -a "$job_dir/run.log"
    }
    trap finish EXIT
    # Keep the same live stream in the pane and on disk. pipefail preserves
    # Python's exit status when tee succeeds.
    (
        printf '[%s] %s\n' "$(date -Is)" "$PWD"
        source "$conda_root/etc/profile.d/conda.sh"
        conda activate splendor
        export PYTHONPATH="$root/src" PYTHONUNBUFFERED=1
        export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
        export TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-4}
        export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-"$root/runtime/torchinductor_cache"}
        queue "$@"
    ) 2>&1 | tee -a "$job_dir/run.log"
    exit
fi

if [[ ${1-} == --dry-run ]]; then
    preview=yes
    shift
fi
case ${1-} in
    -h|--help|'') usage; exit 0 ;;
    status)
        if tmux has-session -t "=$session" 2>/dev/null; then
            echo "running $session"
        elif [[ -f "$logs/latest/exit_code" ]]; then
            echo "finished exit=$(cat "$logs/latest/exit_code")"
        elif [[ -d "$logs/latest" ]]; then
            echo "session ended without an exit code"
        else
            echo "no R41 job yet"
        fi
        if [[ -f "$logs/latest/run.log" ]]; then
            readlink -f "$logs/latest/run.log"
            tail -n 8 "$logs/latest/run.log"
        fi
        exit 0 ;;
    logs) exec tail -n 40 -f "$logs/latest/run.log" ;;
    attach) exec tmux attach-session -t "=$session" ;;
    p0|p1|p3) if (( $# > 1 )) && [[ $2 != --stage ]]; then usage >&2; exit 2; fi ;;
    both|p0-six|p31|p32|p33) if (( $# != 1 )); then usage >&2; exit 2; fi ;;
    *) usage >&2; exit 2 ;;
esac

if [[ $preview == yes ]]; then
    queue "$@"
    exit 0
fi
if tmux has-session -t "=$session" 2>/dev/null; then
    echo "$session already running. Use scripts/r41_tmux.sh status or attach." >&2
    exit 1
fi
conda_root=$(conda info --base)
mkdir -p "$logs"
job_dir=$(mktemp -d "$logs/$(date +%Y%m%d-%H%M%S)-$1.XXXXXX")
touch "$job_dir/run.log"
tmux new-session -d -s "$session" -c "$root" bash "$root/scripts/r41_tmux.sh" \
    --worker "$job_dir" "$conda_root" "$@"
ln -sfn "$job_dir" "$logs/latest"
printf 'Started %s\nLog: %s/run.log\n' "$session" "$job_dir"
