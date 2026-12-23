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

"""Complete a seven-dimensional OpenVLA action after one verification pass."""

from __future__ import annotations

from dataclasses import dataclass

ACTION_DIM = 7


def use_verified_suffix(step: int, suffix_steps: int, *, has_history: bool) -> bool:
    """Run a full decode first, then up to N single-verification actions."""
    if step < 0 or suffix_steps < 0:
        raise ValueError("step and suffix_steps must be non-negative")
    return has_history and step % (suffix_steps + 1) != 0


@dataclass(frozen=True)
class ActionTokens:
    """Keep the target roots, accepted drafts and Kalman predictions distinct.

    Each round contributes one target-selected root plus its accepted draft
    prefix. The first prediction after that prefix must use the same degree of
    freedom, even if the prefix contains only the root.
    """

    tokens: tuple[int, ...]
    draft_accepts: tuple[int, ...]
    predicted: int

    @classmethod
    def complete(
        cls,
        prefix: list[int],
        draft_accepts: list[int],
        *,
        vocabulary: range,
        prediction: list[int] | None = None,
    ) -> ActionTokens:
        if (
            not prefix
            or len(prefix) > ACTION_DIM
            or any(n < 0 for n in draft_accepts)
            or len(prefix) != sum(draft_accepts) + len(draft_accepts)
        ):
            raise ValueError("Expected one target root per verified draft prefix")
        remaining = ACTION_DIM - len(prefix)
        if remaining:
            if len(draft_accepts) != 1 or prediction is None or len(prediction) != ACTION_DIM:
                raise ValueError("Incomplete actions require a full, aligned Kalman prediction")
            prefix = prefix + prediction[len(prefix) :]
        if any(token not in vocabulary for token in prefix):
            raise ValueError("OpenVLA generated a token outside the action vocabulary")
        return cls(tuple(prefix), tuple(draft_accepts), remaining)
