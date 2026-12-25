# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise asynchronous save coordination without starting workers."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from megatron.training import async_utils, checkpointing


@pytest.fixture
def queue(monkeypatch):
    pending = []
    events = []

    class Calls:
        def __init__(self, persistent, cpu_shm_mode=False):
            events.append(("open", persistent, cpu_shm_mode))

        @staticmethod
        def warmup_persistent_caller(
            rank, cpu_priority, io_priority, mp_mode=None, cpu_shm_mode=False
        ):
            events.append(("warmup", rank, cpu_priority, io_priority, mp_mode, cpu_shm_mode))

        def schedule_async_request(self, request):
            pending.append(request)

        def get_num_unfinalized_calls(self):
            return len(pending)

        def maybe_finalize_async_calls(self, blocking, no_dist):
            events.append(("finalize", blocking, no_dist))
            if blocking:
                pending.clear()

        def close(self, abort=False):
            events.append(("close", abort))

    args = SimpleNamespace(
        async_strategy="mcore",
        async_save=True,
        use_persistent_ckpt_worker=False,
        async_ckpt_cpu_priority=3,
        async_ckpt_io_priority=5,
        async_ckpt_use_cpu_shm=True,
    )
    metadata = Mock()
    modules = {
        "AsyncCallsQueue": Calls,
        "get_write_results_queue": lambda mp_mode: events.append(("results", mp_mode)),
    }

    def strategy(name, component=None):
        return name, metadata if component else modules

    monkeypatch.setattr(async_utils, "get_args", lambda: args)
    monkeypatch.setattr(async_utils, "get_async_strategy", strategy)
    monkeypatch.setattr(async_utils, "_async_calls_queue", None)
    monkeypatch.setattr(async_utils, "_results_queue", None)
    monkeypatch.setattr(checkpointing, "_deletion_processes", [])
    return SimpleNamespace(args=args, events=events, metadata=metadata, pending=pending)


def test_nonblocking_poll_reaps_only_finished_tasks_and_shutdown_drains_queue(queue):
    done, active = Mock(), Mock()
    done.is_alive.return_value = False
    active.is_alive.return_value = True
    checkpointing._deletion_processes.extend([done, active])
    assert async_utils.is_empty_async_queue()
    for i in [1, 2]:
        async_utils.schedule_async_save(i)
    assert queue.pending == [1, 2] and not async_utils.is_empty_async_queue()
    async_utils.maybe_finalize_async_save()
    done.join.assert_called_once_with()
    active.join.assert_not_called()
    assert checkpointing._deletion_processes == [active]
    async_utils.maybe_finalize_async_save(blocking=True, terminate=True)
    active.join.assert_called_once_with()
    assert not checkpointing._deletion_processes and async_utils.is_empty_async_queue()
    assert queue.events == [
        ("open", False, False),
        ("finalize", False, False),
        ("finalize", True, False),
        ("close", False),
    ]


@pytest.mark.parametrize("strategy", ["nvrx", "mcore"])
def test_worker_options_follow_backend_and_abort_invalidates_cached_metadata(
    queue, strategy, monkeypatch
):
    queue.args.async_strategy = strategy
    async_utils.init_persistent_async_worker(0, mp_mode="spawn")
    shm = strategy == "nvrx"
    assert queue.events == [
        ("open", True, shm),
        ("warmup", 0, 3, 5, None if shm else "spawn", shm),
        ("results", "fork"),
    ]
    results = Mock()
    monkeypatch.setattr(async_utils, "_results_queue", results)
    async_utils.reset_persistent_async_worker(strategy)
    assert queue.events[-1] == ("close", True)
    results._manager.shutdown.assert_called_once_with()
    queue.metadata.clear_metadata_cache.assert_called_once_with()
    assert async_utils._results_queue is None and async_utils._async_calls_queue is None
