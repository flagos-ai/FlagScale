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

# Train task (Ascend): Python requirements plus training source dependencies.
# The Ascend CANN runtime and torch_npu are supplied by the base image/host.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../utils/utils.sh"
source "$SCRIPT_DIR/../utils/pkg_utils.sh"
source "$SCRIPT_DIR/../utils/retry_utils.sh"

PROJECT_ROOT=$(get_project_root)
DEBUG="${FLAGSCALE_DEBUG:-false}"
RETRY_COUNT="${FLAGSCALE_RETRY_COUNT:-3}"
FLAGSCALE_HOME="${FLAGSCALE_HOME:-/opt/flagscale}"
FLAGSCALE_DEPS="${FLAGSCALE_DEPS:-$FLAGSCALE_HOME/deps}"
TE_REPO="${FLAGSCALE_TE_REPO:-https://github.com/flagos-ai/TransformerEngine-FL.git}"
TE_REF="${FLAGSCALE_TE_REF:-}"
MEGATRON_REPO="${FLAGSCALE_MEGATRON_REPO:-https://github.com/flagos-ai/Megatron-LM-FL.git}"
MEGATRON_REF="${FLAGSCALE_MEGATRON_REF:-}"
REQ_FILE="$PROJECT_ROOT/requirements/ascend/train.txt"
CONSTRAINTS_FILE="$PROJECT_ROOT/requirements/ascend/constraints.txt"

SRC_DEPS_LIST="transformer-engine megatron-lm"

while [[ $# -gt 0 ]]; do
    case $1 in --debug) DEBUG=true; shift ;; *) shift ;; esac
done

# Keep runtime-provided profiler and FlagGems packages on the Ascend-specific
# compatibility set while allowing callers to add their own constraints.
if [ -f "$CONSTRAINTS_FILE" ]; then
    export PIP_CONSTRAINT="$CONSTRAINTS_FILE${PIP_CONSTRAINT:+ $PIP_CONSTRAINT}"
fi

download_github_source() {
    local repo=$1
    local ref=$2
    local target=$3
    local allow_submodules=${4:-false}
    local repository_path="${repo#https://github.com/}"
    repository_path="${repository_path%.git}"

    [ "$repository_path" != "$repo" ] || {
        log_error "Ascend source archives require a GitHub HTTPS repository: $repo"
        return 1
    }
    ref="${ref:-main}"

    local archive_path
    archive_path=$(mktemp) || return 1
    local branch_url="https://codeload.github.com/$repository_path/tar.gz/refs/heads/$ref"
    local ref_url="https://codeload.github.com/$repository_path/tar.gz/$ref"
    set_step "Downloading $(basename "$repository_path") source archive at $ref"
    retry -d "$DEBUG" "$RETRY_COUNT" "rm -rf '$target' && mkdir -p '$target' && \
        (curl --fail --location --retry 2 '$branch_url' -o '$archive_path' || \
         curl --fail --location --retry 2 '$ref_url' -o '$archive_path') && \
        tar -xzf '$archive_path' --strip-components=1 -C '$target'" || {
        rm -f "$archive_path"
        return 1
    }
    rm -f "$archive_path"
    if [ -f "$target/.gitmodules" ] && [ "$allow_submodules" != true ]; then
        log_error "Source archive $repo@$ref declares submodules; archive installation cannot omit them"
        rm -rf "$target"
        return 1
    fi
}

install_pip() {
    if is_phase_enabled task; then
        [ ! -f "$REQ_FILE" ] && { log_info "train.txt not found"; return 0; }
        set_step "Installing Ascend train requirements"
        local req_file="$REQ_FILE"
        local temp_req_root=""
        local rc=0
        # common.txt is shared by all platforms and currently pins PyYAML
        # 6.0.3. FlagGems in the Ascend runtime requires exactly 6.0.1, so
        # rewrite only a temporary requirements tree for this platform.
        if grep -qiE '^pyyaml==6\.0\.3[[:space:]]*$' \
            "$PROJECT_ROOT/requirements/common.txt"; then
            temp_req_root=$(mktemp -d)
            cp -a "$PROJECT_ROOT/requirements/." "$temp_req_root/"
            sed -E 's/^pyyaml==6\.0\.3[[:space:]]*$/pyyaml==6.0.1/' \
                "$temp_req_root/common.txt" > "$temp_req_root/common.txt.ascend" || return 1
            mv "$temp_req_root/common.txt.ascend" "$temp_req_root/common.txt"
            req_file="$temp_req_root/ascend/train.txt"
        fi
        retry_pip_install -d "$DEBUG" "$req_file" "$RETRY_COUNT" || rc=$?
        [ -n "$temp_req_root" ] && rm -rf "$temp_req_root"
        [ "$rc" -eq 0 ] || return "$rc"
        log_success "Ascend train requirements installed"
    else
        local pkgs
        pkgs=$(get_pip_deps_for_requirements "$REQ_FILE")
        [ -z "$pkgs" ] && return 0
        set_step "Installing Ascend train pip packages (override)"
        run_cmd -d "$DEBUG" "$(get_pip_cmd)" install \
            --root-user-action=ignore $pkgs || return 1
        log_success "Ascend train pip packages installed"
    fi
}

remove_incompatible_optional_otel_packages() {
    local pip_cmd
    pip_cmd=$(get_pip_cmd)
    local incompatible=()
    for package in opentelemetry-exporter-otlp-common opentelemetry-exporter-http-transport; do
        $pip_cmd show "$package" &>/dev/null && incompatible+=("$package")
    done
    [ "${#incompatible[@]}" -eq 0 ] && return 0

    # These split-out packages require the newer SDK 1.45 line, while CANN's
    # ms-service-profiler pins the 1.33 exporter pair. The 1.33 exporters do
    # not depend on either package.
    set_step "Removing incompatible optional OpenTelemetry transport packages"
    run_cmd -d "$DEBUG" "$pip_cmd" uninstall -y "${incompatible[@]}"
}

ensure_python_config() {
    command -v python3-config &>/dev/null && return 0

    local python_bin
    python_bin=$(command -v python || command -v python3) || return 1
    local python_config
    python_config="$(dirname "$python_bin")/python3-config"

    set_step "Installing python3-config for Ascend dataset helpers"
    if [ "$DEBUG" = true ]; then
        log_info "Would install $python_config"
        return 0
    fi

    cat >"$python_config" <<EOF
#!$python_bin
import sys
import sysconfig

if sys.argv[1:] != ["--extension-suffix"]:
    raise SystemExit("python3-config shim only supports --extension-suffix")
suffix = sysconfig.get_config_var("EXT_SUFFIX")
if not suffix:
    raise SystemExit("Python EXT_SUFFIX is unavailable")
print(suffix)
EOF
    chmod 0755 "$python_config"
    "$python_config" --extension-suffix >/dev/null || return 1
    log_success "python3-config ready"
}

transformer_engine_ready() {
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 TE_FL_SKIP_CUDA=1 python -c '
from transformer_engine.pytorch import DotProductAttention, LayerNormLinear
from transformer_engine.pytorch.fp8 import FP8GlobalStateManager, fp8_autocast
' &>/dev/null
}

megatron_lm_ready() {
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        TE_FL_SKIP_CUDA=1 python -c '
from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.extensions.transformer_engine_spec_provider import TESpecProvider
from megatron.core.models.gpt import GPTModel

assert HAVE_TE
assert TESpecProvider is not None
' &>/dev/null
}

install_transformer_engine() {
    if [ "${FLAGSCALE_FORCE_BUILD:-false}" != true ] && transformer_engine_ready; then
        local version
        version=$(get_package_version "transformer-engine")
        log_info "TransformerEngine-FL is ready (version: ${version:-unknown}), skipping"
        return 0
    fi

    set_step "Installing TransformerEngine-FL for Ascend"
    mkdir -p "$FLAGSCALE_DEPS"
    download_github_source "$TE_REPO" "$TE_REF" \
        "$FLAGSCALE_DEPS/TransformerEngine-FL" true || return 1

    local npu_init="$FLAGSCALE_DEPS/TransformerEngine-FL/transformer_engine/plugin/core/backends/vendor/npu/__init__.py"
    if [ "$DEBUG" != true ] && [ ! -f "$npu_init" ]; then
        log_error "TransformerEngine-FL ref ${TE_REF:-default} is missing the NPU backend package"
        return 1
    fi
    local pip_cmd
    pip_cmd=$(get_pip_cmd)
    run_cmd -d "$DEBUG" bash -c "cd '$FLAGSCALE_DEPS/TransformerEngine-FL' && \
        TORCH_DEVICE_BACKEND_AUTOLOAD=0 TE_FL_SKIP_CUDA=1 \
        NVTE_SKIP_SUBMODULE_CHECKS_DURING_BUILD=1 \
        $pip_cmd install --root-user-action=ignore \
        --no-build-isolation ." || return 1
    log_success "TransformerEngine-FL ready"
}

install_megatron_lm() {
    if [ "${FLAGSCALE_FORCE_BUILD:-false}" != true ] && \
        megatron_lm_ready; then
        local version
        version=$(get_package_version "megatron-core")
        log_info "megatron-core is importable (version: ${version:-unknown}), skipping"
        return 0
    fi

    set_step "Installing Megatron-LM-FL for Ascend"
    mkdir -p "$FLAGSCALE_DEPS"
    download_github_source "$MEGATRON_REPO" "$MEGATRON_REF" \
        "$FLAGSCALE_DEPS/Megatron-LM-FL" || return 1
    local pip_cmd
    pip_cmd=$(get_pip_cmd)
    local -a python_compat_args=()
    if [ "${FLAGSCALE_ALLOW_PYTHON311:-false}" = true ] && \
        python -c 'import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 11) else 1)'; then
        # The TE Ascend validation image is Python 3.11 while current
        # Megatron-LM-FL metadata declares >=3.12. This keeps the experiment
        # reproducible without changing the upstream package metadata.
        python_compat_args+=(--ignore-requires-python)
    fi
    run_cmd -d "$DEBUG" bash -c "cd '$FLAGSCALE_DEPS/Megatron-LM-FL' && \
        TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
        $pip_cmd install --root-user-action=ignore --no-build-isolation \
        ${python_compat_args[*]} . -v" || return 1
    log_success "Megatron-LM-FL ready"
}

install_src() {
    if is_only_pip && ! has_src_deps_for_phase "$SRC_DEPS_LIST"; then
        log_info "Skipping source deps (only-pip mode)"
        return 0
    fi
    is_phase_enabled task || has_src_deps_for_phase "$SRC_DEPS_LIST" || return 0

    should_install_src task "transformer-engine" && {
        install_transformer_engine || die "TransformerEngine-FL failed"
    }
    should_install_src task "megatron-lm" && {
        install_megatron_lm || die "Megatron-LM-FL failed"
    }
}

validate_training_stack() {
    set_step "Validating Ascend training stack"
    if [ "$DEBUG" = true ]; then
        log_info "Would validate Megatron-LM-FL and TransformerEngine-FL integration"
        return 0
    fi

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        TE_FL_SKIP_CUDA=1 python -c '
import transformer_engine
from transformer_engine.pytorch import DotProductAttention, LayerNormLinear
from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.extensions.transformer_engine_spec_provider import TESpecProvider

assert HAVE_TE, "Megatron-LM-FL did not detect TransformerEngine-FL"
assert TESpecProvider is not None, "TransformerEngine spec provider is unavailable"
' || return 1
    log_success "Ascend training stack ready"
}

main() {
    install_pip || die "Ascend train pip failed"
    remove_incompatible_optional_otel_packages || \
        die "Incompatible OpenTelemetry package cleanup failed"
    ensure_python_config || die "python3-config setup failed"
    install_src
    validate_training_stack || die "Ascend training stack validation failed"
}

main
