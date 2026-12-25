# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check tool selection with small deterministic embeddings and no downloads."""

import sys
import urllib.request
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
import torch

from flagscale.agent.tool_match import ToolMatcher, ToolRegistry


def tool(name, description):
    return {"function": {"name": name, "description": description}}


@pytest.fixture
def model_loader(monkeypatch):
    # Import and connectivity checks must be isolated even on machines with a model cache.
    loader = Mock()
    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=loader)
    )
    monkeypatch.setattr(urllib.request, "urlopen", Mock())
    return loader


@pytest.mark.parametrize("failure", ["missing", "offline", "load"])
def test_unavailable_model_redistributes_scores_to_keywords_and_category(
    model_loader, monkeypatch, failure
):
    if failure == "missing":
        monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    elif failure == "offline":
        urllib.request.urlopen.side_effect = TimeoutError()
    else:
        model_loader.side_effect = OSError("model unavailable")
    registry = ToolRegistry()
    if failure != "load":
        model_loader.assert_not_called()
    assert registry.get_degradation_status() == {
        "semantic": True,
        "keyword": False,
        "category": False,
    }
    assert registry.search_tools("read file") == []
    registry.register_tools([tool("read", "file"), tool("write", "document")], category="file")
    registry.register_tool(tool("locate", "file"), category="search")
    results = registry.search_tools("READ read file")
    assert [name for name, _ in results] == ["read", "write", "locate"]
    assert [score for _, score in results] == pytest.approx([1, 1 / 3, 1 / 3])
    assert [name for name, _ in registry.search_tools("read file", "search")] == ["locate"]
    assert registry.search_tools("read file", "unknown") == []
    assert registry.search_tools("") == []


def test_reregistration_moves_tool_and_invalidates_search_index(model_loader):
    model_loader.side_effect = OSError("offline")
    registry = ToolRegistry()
    original = tool("lookup", "search data")
    replacement = tool("lookup", "read report")
    registry.register_tools([{}, {"function": {}}, original], category="search")
    assert registry.get_categories() == ["search"]
    assert registry.search_tools("search data")[0][0] == "lookup"
    assert not registry.get_stats()["needs_refit"]
    registry.register_tool(replacement, category="file")
    assert registry.get_stats()["needs_refit"]
    assert registry.get_stats()["category_breakdown"] == {"file": 1}
    assert registry.get_tool_by_name("lookup") is replacement
    assert registry.get_tool_by_name("missing") is None
    assert registry.get_tools_by_category("search") == []
    assert registry.get_tools_by_category("file") == [replacement]
    assert registry.search_tools("search data") == []
    assert registry.search_tools("read report")[0][0] == "lookup"


@pytest.mark.parametrize("tensor", [True, False], ids=["torch", "numpy"])
def test_cosine_and_lexical_rankings_change_when_components_are_disabled(model_loader, tensor):
    # Perpendicular vectors deliberately disagree with the exact keyword match.
    vectors = {
        "fetch cloud": [2.0, 0.0],
        "read file": [0.0, 3.0],
        "READ file": [4.0, 0.0],
        "write": [1.0, 1.0],
    }

    def encode(texts, convert_to_tensor):
        values = [vectors[text] for text in texts]
        return torch.tensor(values, device="cpu") if tensor else np.array(values)

    model_loader.return_value.encode.side_effect = encode
    registry = ToolRegistry(max_tools=1)
    registry.register_tool(tool("fetch", "cloud"), category="network")
    registry.register_tool(tool("read", "file"), category="file")
    assert registry.search_tools("READ file") == [("fetch", pytest.approx(0.7))]
    registry.set_degradation("semantic")
    assert registry.search_tools("READ file") == [("read", pytest.approx(1.0))]
    registry.set_degradation("keyword")
    assert registry.search_tools("write") == [("read", 1.0)]
    registry.set_degradation("category")
    assert registry.search_tools("READ file") == []
    snapshot = registry.get_degradation_status()
    registry.reset_degradation()
    assert all(snapshot.values()) and not any(registry.get_degradation_status().values())
    assert sum(registry.get_effective_weights().values()) == pytest.approx(1)
    assert registry.search_tools("READ file")[0][0] == "fetch"
    with pytest.raises(ValueError, match="Unknown degradation component"):
        registry.set_degradation("unsupported")


def test_lazy_fit_query_reuse_and_least_recently_used_eviction(model_loader):
    encode = model_loader.return_value.encode
    encode.side_effect = lambda texts, **kwargs: np.ones((len(texts), 2))
    registry = ToolRegistry()
    registry.matcher._cache_max_size = 2
    registry.register_tools([tool("one", "source"), tool("two", "sources")])
    encode.assert_not_called()

    for query in ["A", "B", "A", "C", "B"]:
        assert len(registry.search_tools(query)) == 2
    assert encode.call_args_list == [
        call(["one source", "two sources"], convert_to_tensor=True),
        *(call([query], convert_to_tensor=True) for query in ["A", "B", "C", "B"]),
    ]
    assert registry.get_stats()["cache_size"] == 2
    registry.clear_cache()
    assert registry.get_stats()["cache_size"] == 0
    assert registry.get_stats()["needs_refit"]
    registry.search_tools("B")
    assert encode.call_args_list[-2:] == [
        call(["one source", "two sources"], convert_to_tensor=True),
        call(["B"], convert_to_tensor=True),
    ]


@pytest.mark.parametrize("failure", ["fit", "query", "dimension mismatch"])
def test_encoder_error_preserves_lexical_threshold_and_order(model_loader, failure):
    encode = model_loader.return_value.encode
    if failure == "fit":
        encode.side_effect = ValueError("bad tool description")
    elif failure == "dimension mismatch":
        encode.side_effect = [np.eye(2), np.ones((1, 3))]
    else:
        encode.side_effect = [np.eye(2), ValueError("bad query"), ValueError("bad query")]
    matcher = ToolMatcher(min_similarity=0.2)
    matcher.fit([tool("read", "file"), tool("write", "file")])
    assert matcher.match_tools("read file") == [("read", pytest.approx(0.25))]


def test_malformed_metadata_does_not_drop_healthy_candidates(model_loader):
    model_loader.side_effect = OSError("model unavailable")
    matcher = ToolMatcher()
    matcher.fit(
        [
            {"function": {"name": "invalid", "description": None}, "category": None},
            {**tool("read", "file"), "category": "file"},
        ]
    )
    assert matcher.match_tools("read file") == [("read", pytest.approx(1.0))]


def test_zero_weights_distribute_only_across_available_components(model_loader):
    model_loader.side_effect = OSError("model unavailable")
    matcher = ToolMatcher()
    weights = matcher.normalize_weights({"semantic": 0, "keyword": 0, "category": 0})
    assert weights.get("semantic", 0) == 0
    assert weights["keyword"] == weights["category"] == 0.5
