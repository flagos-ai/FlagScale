"""Confirm diagnostic log directories on every SSH training node before launch."""

import shlex
import subprocess
import uuid
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

# Run using the same shell and filesystem namespace as the subsequent host script.
# Pass paths as arguments: a configured directory may contain spaces or quotes.
_PUBLISH = """
set -eu
prefix=$1 run=$2 node=$3 private_dir=$4
shift 4
for dir do
    if [ "$dir" = "$private_dir" ]; then
        mkdir -p -m 700 -- "$dir"
    else
        mkdir -p -- "$dir"
    fi
    printf '%s\\n' "$run/$node" > "$dir/$prefix-$node"
done
"""
_VERIFY = """
set -eu
prefix=$1 run=$2 count=$3 retries=$4
shift 4
for dir do
    node=0
    while [ "$node" -lt "$count" ]; do
        marker="$dir/$prefix-$node"
        while [ "$(cat -- "$marker" 2>/dev/null)" != "$run/$node" ]; do
            if [ "$retries" -eq 0 ]; then
                echo "Unreadable or mismatched shared log marker $marker" >&2
                exit 1
            fi
            retries=$((retries - 1))
            sleep 0.2
        done
        node=$((node + 1))
    done
done
"""


def _run(host, args, script, port):
    command = ["sh", "-s", "--", *args]
    if host != "localhost":
        command = ["ssh", "-T", "-p", str(port), "--", host, shlex.join(command)]
    try:
        subprocess.run(command, input=script, text=True, check=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Shared log directory check failed on {host} for {args[4:]}") from exc


def prepare_shared_log_dirs(hosts, port, trace, heartbeat):
    directories = []
    retention_dir = ""
    if trace and trace.enabled:
        directories.append(trace.trace_dir)
        if trace.retention_window_bytes:
            retention_dir = str(Path(trace.trace_dir) / "retention")
            directories.append(retention_dir)
    if heartbeat and heartbeat.enabled:
        directories.append(heartbeat.heartbeat_dir)
    if len(hosts) < 2 or not directories:
        return

    directories = list(dict.fromkeys(directories))
    run_id = trace.run_id if trace and trace.enabled else heartbeat.run_id
    # Unique even if a caller retries with the same run ID or reuses a custom directory.
    prefix = ".flagscale-ready-" + uuid.uuid4().hex
    # Finish all writes before the first peer lookup. A lookup made too early can
    # leave a negative NFS directory entry even after the other node creates it.
    with ThreadPoolExecutor(max_workers=min(32, len(hosts))) as pool:
        publish_args = [
            [prefix, run_id, str(i), retention_dir, *directories] for i in range(len(hosts))
        ]
        list(pool.map(partial(_run, script=_PUBLISH, port=port), hosts, publish_args))
        verify_args = [prefix, run_id, str(len(hosts)), "500", *directories]
        list(pool.map(partial(_run, args=verify_args, script=_VERIFY, port=port), hosts))
