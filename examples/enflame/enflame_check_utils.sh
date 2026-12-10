fail() {
    echo "FAIL: $*"
    FAILED=1
}

warn() {
    echo "WARN: $*"
    WARNED=1
}

ok() {
    echo "OK: $*"
}

require_dir() {
    if [[ -d "$1" ]]; then
        ok "directory exists: $1"
    else
        fail "missing directory: $1"
    fi
}

require_file() {
    if [[ -f "$1" ]]; then
        ok "file exists: $1"
    else
        fail "missing file: $1"
    fi
}

report_preflight_result() {
    if (( FAILED != 0 )); then
        echo
        echo "Preflight failed. Fix FAIL items before training."
        exit 1
    fi

    if (( WARNED != 0 )); then
        echo
        echo "Preflight passed with warnings."
        exit 0
    fi

    echo
    echo "Preflight passed."
}
