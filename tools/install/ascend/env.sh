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

# =============================================================================
# FlagScale Ascend Environment Variables
# =============================================================================
#
# Self-contained environment setup for Ascend NPU platform.
# Includes all common + Ascend-specific variables.
#
# Usage:
#   - Development: source tools/install/ascend/env.sh
#   - Docker: Sourced via /etc/profile.d/flagscale-env.sh
#
# Variables can be overridden by setting them before sourcing this file.
#
# FLAGSCALE_HOME is the root directory for all FlagScale installations:
#   - $FLAGSCALE_HOME/miniconda3  - Conda installation
#   - $FLAGSCALE_HOME/venv        - UV virtual environment
#   - $FLAGSCALE_HOME/deps        - Source dependencies (FlagGems, etc.)
#   - $FLAGSCALE_HOME/downloads   - Cached downloads (miniconda, etc.)
# =============================================================================

# -----------------------------------------------------------------------------
# Root Installation Directory (single source of truth)
# -----------------------------------------------------------------------------
: "${FLAGSCALE_HOME:=/opt/flagscale}"

# -----------------------------------------------------------------------------
# Derived Paths (from FLAGSCALE_HOME)
# -----------------------------------------------------------------------------
: "${UV_PROJECT_ENVIRONMENT:=$FLAGSCALE_HOME/venv}"
: "${FLAGSCALE_CONDA:=$FLAGSCALE_HOME/miniconda3}"
: "${FLAGSCALE_DEPS:=$FLAGSCALE_HOME/deps}"
: "${FLAGSCALE_DOWNLOADS:=$FLAGSCALE_HOME/downloads}"
: "${MPI_HOME:=/usr/local/mpi}"

# -----------------------------------------------------------------------------
# Ascend Configuration
# -----------------------------------------------------------------------------
: "${ASCEND_HOME:=/usr/local/Ascend}"
: "${ASCEND_TOOLKIT_HOME:=$ASCEND_HOME/ascend-toolkit/latest}"

# -----------------------------------------------------------------------------
# UV Configuration
# -----------------------------------------------------------------------------
: "${UV_HTTP_TIMEOUT:=500}"
: "${UV_INDEX_STRATEGY:=unsafe-best-match}"
: "${UV_LINK_MODE:=copy}"

# -----------------------------------------------------------------------------
# Export Variables
# -----------------------------------------------------------------------------
export FLAGSCALE_HOME FLAGSCALE_CONDA FLAGSCALE_DEPS FLAGSCALE_DOWNLOADS
export UV_PROJECT_ENVIRONMENT MPI_HOME ASCEND_HOME ASCEND_TOOLKIT_HOME
export ASCEND_HOME_PATH="$ASCEND_TOOLKIT_HOME"
export ASCEND_OPP_PATH="$ASCEND_TOOLKIT_HOME/opp"
export UV_HTTP_TIMEOUT UV_INDEX_STRATEGY UV_LINK_MODE
export VIRTUAL_ENV="$UV_PROJECT_ENVIRONMENT"

# -----------------------------------------------------------------------------
# PATH Configuration
# -----------------------------------------------------------------------------
export PATH="$UV_PROJECT_ENVIRONMENT/bin:$FLAGSCALE_CONDA/bin:$HOME/.local/bin:$MPI_HOME/bin:$ASCEND_TOOLKIT_HOME/bin:$PATH"
# A nested shell must honor caller overrides, including a CI-provided torchrun.
if [ "${flagscale_inherited_path+x}" ]; then
    flagscale_merge_search_path() {
        local name=$1 incoming=$2 entry merged=""
        local -a entries
        IFS=: read -r -a entries <<< "$incoming:${!name-}"
        for entry in "${entries[@]}"; do
            [ -n "$entry" ] || continue
            case ":$merged:" in
                *":$entry:"*) ;;
                *) merged="${merged:+$merged:}$entry" ;;
            esac
        done
        export "$name=$merged"
    }
    flagscale_merge_search_path PATH "$flagscale_inherited_path"
    flagscale_merge_search_path PYTHONPATH "$flagscale_inherited_pythonpath"
    unset flagscale_inherited_path flagscale_inherited_pythonpath
    unset -f flagscale_merge_search_path
fi
# The Runtime venv exposes Python, while its build tools live in the base prefix.
if ! command -v python3-config >/dev/null 2>&1 && command -v python >/dev/null 2>&1; then
    flagscale_python_prefix=$(python -S -c 'import sys; print(sys.base_prefix)')
    if [ -x "$flagscale_python_prefix/bin/python3-config" ]; then
        export PATH="$PATH:$flagscale_python_prefix/bin"
    fi
    unset flagscale_python_prefix
fi
nnal_library_paths=""
for library_path in \
    "$ASCEND_HOME"/nnal/atb/*/atb/cxx_abi_*/lib \
    "$ASCEND_HOME"/nnal/atb/*/lib \
    "$ASCEND_HOME"/nnal/asdsip/*/lib; do
    [ -d "$library_path" ] || continue
    nnal_library_paths="$nnal_library_paths:$library_path"
done
export LD_LIBRARY_PATH="$ASCEND_TOOLKIT_HOME/lib64$nnal_library_paths:$ASCEND_HOME/driver/lib64:$MPI_HOME/lib64:$MPI_HOME/lib:/usr/local/lib:${LD_LIBRARY_PATH:-}"
