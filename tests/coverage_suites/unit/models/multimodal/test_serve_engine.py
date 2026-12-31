# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Drive a Serve graph through local awaitable handles without starting Ray."""

import asyncio
import importlib.util
import logging
import sys
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import numpy as np
import pytest
from omegaconf import OmegaConf
from pydantic import ValidationError


def _deployment(cls=None, **options):
    """Instantiate bound classes locally and preserve the remote method interface."""

    def decorate(model):
        def bind(*args):
            instance = model(*args)
            if not hasattr(instance, "forward"):
                return instance
            return SimpleNamespace(
                options=options, forward=SimpleNamespace(remote=AsyncMock(wraps=instance.forward))
            )

        model.bind = staticmethod(bind)
        return model

    return decorate(cls) if cls is not None else decorate


@pytest.fixture
def engine(monkeypatch):
    serve = SimpleNamespace(
        deployment=_deployment, ingress=lambda app: lambda cls: cls, start=Mock(), run=Mock()
    )
    app = SimpleNamespace(post=lambda route: lambda func: func)
    plotting = Mock()
    imports = {
        "matplotlib": SimpleNamespace(pyplot=plotting),
        "matplotlib.pyplot": plotting,
        "fastapi": SimpleNamespace(FastAPI=lambda: app),
        "ray": SimpleNamespace(serve=serve, init=Mock()),
        "ray.serve.handle": SimpleNamespace(DeploymentHandle=object),
    }
    spec = importlib.util.find_spec("flagscale.serve.engine")
    module = importlib.util.module_from_spec(spec)
    logger = logging.getLogger("ray.serve")
    level = logger.level
    try:
        with monkeypatch.context() as isolated:
            for name, dependency in imports.items():
                isolated.setitem(sys.modules, name, dependency)
            spec.loader.exec_module(module)
    finally:
        logger.setLevel(level)
    # Isolate the graph layout's random draws and the working directory added by init_task.
    module.np = SimpleNamespace(random=np.random.RandomState(12), array=np.array, linalg=np.linalg)
    monkeypatch.setattr(sys, "path", list(sys.path))
    return module


@pytest.fixture
def config(tmp_path):
    source = tmp_path / "local_models.py"
    source.write_text(
        """
class Input:
    def forward(self, *, text, repeat):
        return text * repeat

class Upper:
    async def forward(self, value):
        return value.upper()

class Count:
    def forward(self, value):
        return len(value)

class Join:
    def forward(self, count, text):
        return {"count": count, "text": text}
"""
    )
    nodes = [
        {"serve_id": "base", "name": "Input", "resources": {"num_replicas": 2, "num_gpus": 0}},
        {"serve_id": "upper", "name": "Upper", "depends": ["base"]},
        {"serve_id": "count", "name": "Count", "depends": ["base"]},
        {
            "serve_id": "join",
            "name": "Join",
            "depends": ["count", "upper"],
            "resources": {"min_replicas": 1, "max_replicas": 3, "max_ongoing_requests": 8},
        },
    ]
    return OmegaConf.create(
        {
            "experiment": {
                "exp_dir": str(tmp_path),
                "exp_name": "example",
                "runner": {
                    "deploy": {
                        "port": 8710,
                        "name": "/example",
                        "request": [
                            {"arg": "text", "type": "str"},
                            {"arg": "repeat", "type": "int", "required": False, "default": 2},
                        ],
                    }
                },
            },
            "serve": [{**node, "module": str(source)} for node in nodes],
        }
    )


@pytest.fixture
def run():
    with closing(asyncio.new_event_loop()) as loop:
        yield loop.run_until_complete


def _request(**data):
    return SimpleNamespace(json=AsyncMock(return_value=data))


def test_diamond_graph_caches_shared_dependency_only_within_request(engine, config, run):
    graph = engine.build_graph(config)
    base = graph.handles["base"]
    assert base.options == {"num_replicas": 2, "ray_actor_options": {"num_gpus": 0}}
    assert graph.handles["join"].options == {
        "ray_actor_options": {},
        "max_ongoing_requests": 8,
        "autoscaling_config": {"min_replicas": 1, "max_replicas": 3},
    }
    assert run(graph(_request(text="ab"))) == {"count": 4, "text": "ABAB"}
    assert run(graph(_request(text="z", repeat="3"))) == {"count": 3, "text": "ZZZ"}
    assert base.forward.remote.await_args_list == [
        call(text="ab", repeat=2),
        call(text="z", repeat=3),
    ]
    assert graph.handles["join"].forward.remote.await_args_list == [call(4, "ABAB"), call(3, "ZZZ")]
    with pytest.raises(ValidationError):
        run(graph(_request(repeat=3)))
    assert base.forward.remote.await_count == 2


def test_failed_dependency_does_not_run_join_or_poison_next_request(engine, config, run):
    graph = engine.build_graph(config)
    upper = graph.handles["upper"].forward.remote
    upper.side_effect = RuntimeError("model failed")
    with pytest.raises(RuntimeError, match="model failed"):
        run(graph(_request(text="abc")))
    graph.handles["join"].forward.remote.assert_not_awaited()
    upper.side_effect = None
    assert run(graph(_request(text="ok"))) == {"count": 4, "text": "OKOK"}


def test_disconnected_return_nodes_are_rejected(engine, config):
    config.serve.pop()
    with pytest.raises(AssertionError, match="Only one return node"):
        engine.build_graph(config)


def test_task_manager_tracks_independent_ids_and_idempotent_deletes(engine, run):
    manager = engine.make_task_manager()
    first = SimpleNamespace(id="a", status="running")
    second = SimpleNamespace(id="b", status="queued")
    assert run(manager.get_task_status(first)) == {"id": "a", "status": "unknown"}
    for task in (first, second):
        assert run(manager.set_task_status(task)) == {"ok": True}
    assert run(manager.get_task_status(first)) == {"id": "a", "status": "running"}
    for _ in range(2):
        assert run(manager.delete_task_status(first)) == {"ok": True}
    assert run(manager.get_task_status(first))["status"] == "unknown"
    assert run(manager.get_task_status(second))["status"] == "queued"


def test_task_initialization_and_route_order(engine, config, tmp_path):
    instance = engine.ServeEngine(config)
    runtime = engine.ray.init.call_args.kwargs["runtime_env"]
    assert runtime["working_dir"] == str(tmp_path)
    assert {"*.ckpt", "*.safetensors", "**/.git/**"} <= set(runtime["excludes"])
    engine.plt.savefig.assert_called_once_with(str(tmp_path / "dag.png"))
    engine.plt.close.assert_called_once_with()
    instance.init_task(pythonpath="custom")
    assert engine.ray.init.call_args.kwargs["runtime_env"]["env_vars"] == {"PYTHONPATH": "custom"}
    assert sys.path.count(str(tmp_path)) == 1
    instance.run_task()
    engine.serve.start.assert_called_once_with(http_options={"host": "0.0.0.0", "port": 8710})
    assert [c.kwargs for c in engine.serve.run.call_args_list] == [
        {"name": "task_manager", "route_prefix": "/manager", "blocking": False},
        {"name": "example", "route_prefix": "/example", "blocking": True},
    ]


def test_management_route_is_reserved(engine, config):
    config.experiment.runner.deploy.name = "/manager"
    instance = engine.ServeEngine(config)
    with pytest.raises(AssertionError, match="/manager"):
        instance.run_task()
    engine.serve.run.assert_not_called()


def test_missing_deployment_prevents_initialization(engine, config):
    del config.experiment.runner.deploy
    with pytest.raises(ValueError, match="deploy is missing"):
        engine.ServeEngine(config)
    engine.ray.init.assert_not_called()


@pytest.mark.parametrize("name, error", [("Missing", "not found"), ("Input", None)])
def test_loading_local_logic_restores_import_path(engine, config, name, error):
    path = config.serve[0].module
    before = sys.path[:]
    if error:
        with pytest.raises(ImportError, match=error):
            engine.load_class_from_file(path, name)
    else:
        cls = engine.load_class_from_file(path, name)
        assert cls().forward(text="b", repeat=3) == "bbb"
    assert sys.path == before


def test_nested_request_types_validate_and_resolve_defaults(engine):
    spec = OmegaConf.create(
        [
            {"arg": "items", "type": "dict[str, list[int]]"},
            {"arg": "tag", "type": "Optional[str]", "required": False, "default": None},
        ]
    )
    schema = engine.build_request_model(spec)
    item = schema(items={"a": ["4", 6]})
    assert item.items == {"a": [4, 6]} and item.tag is None
    with pytest.raises(ValidationError):
        schema(items={"a": ["invalid"]})


@pytest.mark.parametrize(
    "spec, error",
    [
        ({"arg": "x"}, "must be a list"),
        ([{"type": "str"}], "Missing 'arg'"),
        ([{"arg": "x"}], "Missing 'type'"),
        ([{"arg": "x", "type": "str", "required": False}], "Default value"),
    ],
)
def test_invalid_request_definitions_fail_before_serving(engine, spec, error):
    with pytest.raises(ValueError, match=error):
        engine.build_request_model(OmegaConf.create(spec))


@pytest.mark.parametrize(
    "expression, error",
    [
        ("", "Invalid type string"),
        ("list[", "Invalid type expression"),
        ("Unknown", "Unknown type"),
        ("str()", "Unsupported syntax"),
        ("typing.Any", "Unsupported syntax"),
        ("(str, int)", "Type not allowed"),
        ("list[int][str]", "Base type not allowed"),
    ],
)
def test_type_parser_rejects_invalid_and_unsupported_expressions(engine, expression, error):
    with pytest.raises(ValueError, match=error):
        engine.parse_type(expression)
