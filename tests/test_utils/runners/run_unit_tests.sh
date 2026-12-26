#!/bin/bash

# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Unit Test Runner
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
source "$SCRIPT_DIR/utils.sh"
source "$PROJECT_ROOT/.github/scripts/set_env_common.sh"
ci_resolve_python_bin

# Defaults
PLATFORM="default"
DEVICE=""
COVERAGE_DIR_INPUT=""
SELECTION_FILE=""

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --platform) PLATFORM="$2"; shift 2 ;;
        --device) DEVICE="$2"; shift 2 ;;
        --selection-file) SELECTION_FILE="$2"; shift 2 ;;
        --coverage-dir) COVERAGE_DIR_INPUT="$2"; shift 2 ;;
        -h|--help) cat <<EOF && exit 0
Usage: $(basename "$0") [OPTIONS]

Run unit tests with platform-specific configurations.

OPTIONS:
    --platform PLATFORM  Platform type (default: default)
    --device DEVICE      Device type (e.g., a100, a800, h100, generic)
                         If not specified, runs tests for all devices in the platform
    --selection-file FILE Validated planned targets (optional)
    --coverage-dir DIR   Optional coverage output directory
    -h, --help           Show this help message

EXAMPLES:
    # Run tests for all devices in the platform
    $(basename "$0") --platform cuda

    # Run tests for specific device
    $(basename "$0") --platform cuda --device a100
    $(basename "$0") --platform default
EOF
        ;;
        *) log_error "Unknown option: $1"; exit 1 ;;
    esac
done

cd "$PROJECT_ROOT"
[ -n "$COVERAGE_DIR_INPUT" ] && export COVERAGE_DIR="$COVERAGE_DIR_INPUT"

# Validate platform
validate_platform "$PLATFORM" "$SCRIPT_DIR" || exit 1

# Function to run unit tests for a specific device
run_unit_tests_for_device() {
    local device="$1"

    log_info "Running unit tests for device: $device"

    # Match the functional runner: the FlagScale training overlay supplies
    # megatron.training while the prepared runtime supplies megatron.core.
    prepared_megatron_dir="${GITHUB_WORKSPACE:-$PROJECT_ROOT/..}/megatron-lm-fl-install"
    if [ -d "$prepared_megatron_dir" ]; then
        export MEGATRON_INSTALL_DIR="$prepared_megatron_dir"
        ci_configure_training_pythonpath
    else
        log_error "Prepared Megatron-LM-FL runtime is required but was not found: $prepared_megatron_dir"
        return 1
    fi
    export PYTHONNOUSERSITE=1
    export FLAGSCALE_TEST_PLATFORM="$PLATFORM"
    export FLAGSCALE_TEST_DEVICE_TYPE="$device"
    export FLAGSCALE_TEST_DIST_BACKEND="${FLAGSCALE_TEST_DIST_BACKEND:-$(default_dist_backend "$PLATFORM")}"
    export FLAGSCALE_TEST_TORCH_DEVICE_TYPE="${FLAGSCALE_TEST_TORCH_DEVICE_TYPE:-$(default_torch_device_type "$PLATFORM")}"

    # Print configuration
    echo "=========================================="
    echo "Running Unit Tests"
    echo "=========================================="
    echo "Platform:    $PLATFORM"
    echo "Device:      $device"
    echo "Backend:     $FLAGSCALE_TEST_DIST_BACKEND"
    echo "Torch device:$FLAGSCALE_TEST_TORCH_DEVICE_TYPE"
    echo "PYTHONPATH:  $PYTHONPATH"
    echo "=========================================="

    # Get unit test patterns from platform configuration
    PATTERNS=$(run_config_python "$PLATFORM" "$SCRIPT_DIR/parse_config.py" \
        --platform "$PLATFORM" --device "$device" --type unit 2>/dev/null) || {
        log_error "Failed to parse test configuration for device: $device"
        return 1
    }

    # Extract include and exclude patterns using helper
    PATTERN_OUTPUT=$(echo "$PATTERNS" | run_config_python "$PLATFORM" "$SCRIPT_DIR/helpers.py" extract-patterns)
    INCLUDE=$(echo "$PATTERN_OUTPUT" | grep "^INCLUDE=" | cut -d= -f2-)
    EXCLUDE=$(echo "$PATTERN_OUTPUT" | grep "^EXCLUDE=" | cut -d= -f2-)
    CONFIGURED_NPROC=$(echo "$PATTERN_OUTPUT" | grep "^NPROC_PER_NODE=" | cut -d= -f2-)

    # Build coverage config if COVERAGE_DIR is set
    local evidence_args=()
    USE_COVERAGE=false
    if [ -n "${COVERAGE_DIR:-}" ]; then
        USE_COVERAGE=true
        mkdir -p "$COVERAGE_DIR"
        COVERAGERC="$COVERAGE_DIR/.coveragerc"
        cat > "$COVERAGERC" <<EOF
[run]
parallel = true
source = $PROJECT_ROOT
data_file = $COVERAGE_DIR/.coverage
EOF
        # Product Unit verifies the merged report against every planned rank.
        local combine_args=()
        if [[ "${FLAGSCALE_UNIT_SUPPLEMENT:-0}" == 1 || "${FLAGSCALE_KEEP_UNIT_RANKS:-0}" == 1 ]]; then
            echo 'context = unit-${RANK-merge}' >> "$COVERAGERC"
            combine_args+=(--keep)
            if [[ "${FLAGSCALE_UNIT_SUPPLEMENT:-0}" == 1 ]]; then
                evidence_args+=(--output-root "$COVERAGE_DIR/evidence")
            fi
        fi
        if [ "$PLATFORM" = "enflame" ]; then
            cat >> "$COVERAGERC" <<EOF
omit = */_remote_module_non_scriptable

[report]
ignore_errors = true
EOF
        elif [ "$PLATFORM" = "ascend" ] || [ "$PLATFORM" = "ppu" ] || [ "$PLATFORM" = "iluvatar" ]; then
            cat >> "$COVERAGERC" <<EOF
omit = */_remote_module_non_scriptable
EOF
        fi
    fi

    # Use the configured unit-test topology, or all visible accelerators.
    NPROC=${CONFIGURED_NPROC:-$(detect_accelerator_count "$PLATFORM")}
    if ! [[ "$NPROC" =~ ^[0-9]+$ ]] || [ "$NPROC" -le 0 ]; then
        log_error "Invalid unit nproc_per_node: $NPROC"
        return 1
    fi
    log_info "Using $NPROC process(es) for unit tests"

    # Use 'coverage run' instead of pytest-cov to avoid SQLite concurrent write conflicts:
    # each torchrun rank writes its own .coverage.<host>.<pid>.<random> fragment independently.
    if [ "$USE_COVERAGE" = true ] && [ "$PLATFORM" = "enflame" ]; then
        # Match ci_configure_training_pythonpath so megatron.training comes from
        # this checkout even when the installed package has an __init__.py.
        export CI_TRAINING_OVERLAY_DIR="${CI_TRAINING_OVERLAY_DIR:-$PROJECT_ROOT/flagscale/train}"
        # torch_gcu is imported by a site .pth file before coverage starts.
        # Start the worker without site initialization, then add the regular
        # package and project paths explicitly so coverage initializes first.
        COVERAGE_BOOTSTRAP=$'import os, runpy, sys, sysconfig\n'
        COVERAGE_BOOTSTRAP+=$'training_paths = [os.environ.get("CI_TRAINING_OVERLAY_DIR", ""), os.environ.get("MEGATRON_INSTALL_DIR", ""), os.environ.get("PROJECT_ROOT", "")]\n'
        COVERAGE_BOOTSTRAP+=$'training_paths += [path for path in os.environ.get("PYTHONPATH", "").split(os.pathsep) if path]\n'
        COVERAGE_BOOTSTRAP+=$'sys.path[:0] = [path for path in training_paths if path] + [sysconfig.get_path("purelib"), sysconfig.get_path("platlib")]\n'
        COVERAGE_BOOTSTRAP+=$'sys.argv = sys.argv[1:]\nrunpy.run_module("coverage", run_name="__main__")'
        RUNNER_CMD=(--no-python "$CI_PYTHON_BIN" -S -E -c "$COVERAGE_BOOTSTRAP" coverage run "--rcfile=$COVERAGERC" -m pytest)
    elif [ "$USE_COVERAGE" = true ]; then
        RUNNER_CMD=(-m coverage run "--rcfile=$COVERAGERC" -m pytest)
    else
        RUNNER_CMD=(-m pytest)
    fi

    TEST_TARGETS="tests/unit_tests/"
    if [ -n "$INCLUDE" ] && [ "$INCLUDE" != "*" ]; then
        TEST_TARGETS="$INCLUDE"
    fi
    read -r -a TEST_TARGET_ARGS <<< "$TEST_TARGETS"
    if [ -n "$SELECTION_FILE" ]; then
        # Selection is configuration data. Reuse the platform-aware helper so
        # vendor .pth startup output cannot become pytest file arguments.
        selected_targets=$(run_config_python "$PLATFORM" "$PROJECT_ROOT/.github/scripts/ci/flagcicd_unit.py" \
            --selection-file "$SELECTION_FILE" --device "$device") || return 1
        if [ -n "$selected_targets" ]; then
            read -r -a TEST_TARGET_ARGS <<< "$selected_targets"
            if [[ "${TEST_TARGET_ARGS[0]}" == tests/coverage_suites/* ]]; then
                if [[ "${FLAGSCALE_UNIT_SUPPLEMENT:-0}" != 1 || "$USE_COVERAGE" != true ]]; then
                    log_error "Coverage suites require the isolated supplemental worker"
                    return 1
                fi
                "$CI_PYTHON_BIN" "$PROJECT_ROOT/.github/scripts/ci/coverage_preflight.py" \
                    "$SELECTION_FILE" "$PLATFORM" "$device" "$NPROC" "$COVERAGE_DIR/status.json" || return 1
                EXCLUDE=""  # Only the exact registered targets apply to this worker.
                export FLAGSCALE_COVERAGE_TARGETS="$selected_targets"
            fi
        fi
        export FLAGSCALE_CI_JUNIT_DIR="$PROJECT_ROOT/test-results/unit/$device"
        if (( ${#evidence_args[@]} )); then
            export FLAGSCALE_CI_JUNIT_DIR="$COVERAGE_DIR/junit"
        fi
        mkdir -p "$FLAGSCALE_CI_JUNIT_DIR"
        # Remove only this job's previous report files before collecting evidence.
        rm -f "$FLAGSCALE_CI_JUNIT_DIR"/junit-rank-*.xml "$FLAGSCALE_CI_JUNIT_DIR"/collection-rank-*.json
        cp "$SELECTION_FILE" "$FLAGSCALE_CI_JUNIT_DIR/selection.json"
        export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PROJECT_ROOT/.github/scripts/ci"
        RUNNER_CMD+=(-p flagcicd_pytest)
    fi

    PYTEST_CMD=(torchrun "--nproc_per_node=$NPROC" "${RUNNER_CMD[@]}" "${TEST_TARGET_ARGS[@]}" -v --tb=short --durations=20 --durations-min=1)
    wait_for_gpu || return 1
    # Apply exclude patterns if any
    if [ -n "$EXCLUDE" ]; then
        read -r -a EXCLUDE_ARGS <<< "$EXCLUDE"
        PYTEST_CMD=(torchrun "--nproc_per_node=$NPROC" "${RUNNER_CMD[@]}" "${EXCLUDE_ARGS[@]}" "${TEST_TARGET_ARGS[@]}" -v --tb=short --durations=20 --durations-min=1)
    fi

    printf -v printable_cmd '%q ' "${PYTEST_CMD[@]}"
    log_info "Command: $printable_cmd"

    # Run unit tests
    set +e
    "${PYTEST_CMD[@]}"
    local test_exit=$?
    set -e

    if [ -n "$SELECTION_FILE" ]; then
        run_config_python "$PLATFORM" "$PROJECT_ROOT/.github/scripts/ci/flagcicd_evidence.py" unit \
            --selection-file "$SELECTION_FILE" --device "$device" \
            --report-dir "$FLAGSCALE_CI_JUNIT_DIR" "${evidence_args[@]}" --exit-code "$test_exit" || test_exit=1
    fi

    # All ranks have exited — safe to combine fragment files and generate report
    if [ "$USE_COVERAGE" = true ]; then
        log_info "Combining distributed coverage data..."
        "$CI_PYTHON_BIN" -m coverage combine --rcfile="$COVERAGERC" "${combine_args[@]}" "$COVERAGE_DIR" || return 1
        "$CI_PYTHON_BIN" "$SCRIPT_DIR/unit_coverage_report.py" "$COVERAGERC" || return 1
    fi

    return $test_exit
}

# If device is specified, run for that device only
if [ -n "$DEVICE" ]; then
    validate_device "$PLATFORM" "$DEVICE" "$SCRIPT_DIR" || exit 1
    run_unit_tests_for_device "$DEVICE"
    EXIT_CODE=$?
else
    # No device specified, run for all devices in the platform
    DEVICE_TYPES=$(get_device_types "$PLATFORM" "$SCRIPT_DIR")

    if [ -z "$DEVICE_TYPES" ] || [ "$DEVICE_TYPES" = "[]" ]; then
        log_error "No device types found for platform: $PLATFORM"
        exit 1
    fi

    log_info "Running tests for all devices: $DEVICE_TYPES"

    # Parse device types using helper
    DEVICES=$(echo "$DEVICE_TYPES" | run_config_python "$PLATFORM" "$SCRIPT_DIR/helpers.py" parse-devices)

    OVERALL_EXIT_CODE=0
    for device in $DEVICES; do
        if ! run_unit_tests_for_device "$device"; then
            log_error "Unit tests failed for device: $device"
            OVERALL_EXIT_CODE=1
        fi
        echo ""
    done

    EXIT_CODE=$OVERALL_EXIT_CODE
fi

echo "=========================================="
if [ $EXIT_CODE -eq 0 ]; then
    log_success "Unit tests passed"
else
    log_error "Unit tests failed (exit code: $EXIT_CODE)"
fi
echo "=========================================="

exit $EXIT_CODE
