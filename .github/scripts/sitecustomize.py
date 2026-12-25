"""Select a rank-local Hugging Face dynamic-module cache in CI workers."""

import importlib.util
import os
import sys


def _configure_rank_cache():
    cache_root = os.environ.get("HF_MODULES_CACHE_ROOT")
    local_rank = os.environ.get("LOCAL_RANK")
    if not cache_root or local_rank is None or not local_rank.isdigit():
        return

    node_rank = os.environ.get("GROUP_RANK", "0")
    os.environ["HF_MODULES_CACHE"] = os.path.join(cache_root, f"node_{node_rank}_rank_{local_rank}")


_configure_rank_cache()


def _load_previous_sitecustomize():
    """Preserve sitecustomize hooks supplied by the runtime image."""
    current_file = os.path.realpath(__file__)
    for entry in sys.path:
        candidate = os.path.realpath(os.path.join(entry or os.curdir, "sitecustomize.py"))
        if candidate == current_file or not os.path.isfile(candidate):
            continue

        spec = importlib.util.spec_from_file_location(
            "_flagscale_previous_sitecustomize", candidate
        )
        if spec is None or spec.loader is None:
            continue
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        break


_load_previous_sitecustomize()


def _start_ppu_training_coverage():
    """Only instrument the CLI and torchrun workers of the opt-in Qwen3 run."""
    directory = os.environ.get("FLAGSCALE_PPU_FT_DIR")
    if not directory:
        return
    executable = os.path.basename(sys.argv[0])
    if executable == "flagscale":
        context = "cli"
    elif executable == "train_gpt.py":
        context = f"train-{os.environ['RANK']}"
    else:
        return

    import atexit
    import json
    from pathlib import Path

    import coverage

    collector = coverage.Coverage(
        config_file=False,
        data_file=os.path.join(directory, ".coverage"),
        data_suffix=True,
        context=context,
        include=[
            str(Path(__file__).resolve().parents[2] / pattern)
            for pattern in ("flagscale/*", "tools/*", "run.py")
        ],
    )

    def save():
        collector.stop()
        collector.save()
        # Query the already initialized runtime only. Loading torch here could
        # make a worker that never trained look like a device execution.
        torch = sys.modules.get("torch")
        if context.startswith("train-") and torch is not None and torch.cuda.is_initialized():
            device = {
                "world_size": int(os.environ["WORLD_SIZE"]),
                "local_rank": int(os.environ["LOCAL_RANK"]),
                "device": torch.cuda.current_device(),
                "visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "device_name": torch.cuda.get_device_name(),
                "torch_version": str(torch.__version__),
            }
            with (Path(directory) / f"{context}.device.json").open("x") as f:
                json.dump(device, f)

    collector.start()
    atexit.register(save)


_start_ppu_training_coverage()
