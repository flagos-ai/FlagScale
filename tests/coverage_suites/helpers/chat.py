# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
def turn(answer):
    return [
        {"role": "system", "content": "sky"},
        {"role": "user", "content": "red"},
        {"role": "assistant", "content": answer},
    ]
