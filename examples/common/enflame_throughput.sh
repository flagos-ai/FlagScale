wait_and_summarize_throughput() {
    local log_file="$1"
    local summary_file="$2"
    local train_iters="$3"
    local wait_timeout="$4"
    local error_mode="$5"
    local log_dir
    log_dir="$(dirname "$log_file")"
    local ready=0
    local start_time=$SECONDS

    while (( SECONDS - start_time < wait_timeout )); do
        if grep -q "after training is done" "$log_file" 2>/dev/null; then
            ready=1
            break
        fi
        if grep -q "Traceback (most recent call last)" "$log_file" 2>/dev/null; then
            if [[ "$error_mode" == "detail" ]]; then
                echo "Training failed. Error lines from $log_dir:"
                grep -R -n -E "Traceback|RuntimeError|Error|Exception|FAILED|assert" "$log_dir" 2>/dev/null | tail -n 120 || true
                echo "Training failed. Last 80 lines of $log_file:"
            else
                echo "Training failed. Last 80 lines:"
            fi
            tail -n 80 "$log_file"
            exit 1
        fi
        sleep 10
    done

    if (( ready == 0 )); then
        echo "Timeout waiting for training completion: $log_file" >&2
        exit 1
    fi

    "$PYTHON_BIN" - "$log_file" "$summary_file" "$train_iters" <<'PY'
import re
import statistics
import sys
from pathlib import Path

log_path = Path(sys.argv[1])
summary_path = Path(sys.argv[2])
total_iters = int(sys.argv[3])
text = log_path.read_text(encoding="utf-8", errors="ignore")
pattern = (
    r"iteration\s+(\d+)/\s+\d+\s*\|.*?"
    r"elapsed time per iteration \(ms\):\s*([\d.]+).*?"
    r"throughput per GPU \(TFLOP/s/GPU\):\s*([\d.]+)"
)
values = {
    int(step): (float(elapsed), float(throughput))
    for step, elapsed, throughput in re.findall(pattern, text)
}
start = min(6, total_iters)
end = max(start, total_iters)
window = [values[step] for step in range(start, end + 1) if step in values]
missing = [step for step in range(start, end + 1) if step not in values]
if not window:
    raise SystemExit(f"No throughput values found in {log_path}")
elapsed_values = [item[0] for item in window]
throughput_values = [item[1] for item in window]
lines = [
    f"window: iterations {start}-{end}",
    f"missing iterations: {missing}",
    f"elapsed mean ms: {statistics.mean(elapsed_values):.2f}",
    f"elapsed median ms: {statistics.median(elapsed_values):.2f}",
    f"elapsed min ms: {min(elapsed_values):.2f}",
    f"elapsed max ms: {max(elapsed_values):.2f}",
    f"throughput mean TFLOP/s/GPU: {statistics.mean(throughput_values):.2f}",
    f"throughput median TFLOP/s/GPU: {statistics.median(throughput_values):.2f}",
    f"throughput min TFLOP/s/GPU: {min(throughput_values):.2f}",
    f"throughput max TFLOP/s/GPU: {max(throughput_values):.2f}",
]
report = "\n".join(lines) + "\n"
summary_path.write_text(report, encoding="utf-8")
print(report, end="")
PY

    echo "Log: $log_file"
    echo "Summary: $summary_file"
}
