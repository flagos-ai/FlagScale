# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.

"""Run the standard GPT entry point with opt-in MemRift compression.

Keep argument parsing, model construction, data handling, and restart support
in sync with train_gpt. MemRift is enabled by --memrift-enable and the selected
weight and/or activation flags.
"""

import torch.distributed as dist
from train_gpt import main

if __name__ == "__main__":
    try:
        main()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
