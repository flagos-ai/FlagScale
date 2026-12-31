# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dataset revision errors with the Hub client used by Transformers 4."""

from types import SimpleNamespace

import pytest

from flagscale.train.datasets import utils


def test_dataset_revisions_resolve_compatible_versions_from_local_refs(monkeypatch):
    from packaging.version import Version

    repo = "local/gripper"
    refs = SimpleNamespace(
        branches=[SimpleNamespace(name="main"), SimpleNamespace(name="v3.0")],
        tags=[SimpleNamespace(name="v3.1.4"), SimpleNamespace(name="v3.9")],
    )

    def local_refs(self, repo_id, repo_type):
        assert (repo_id, repo_type) == (repo, "dataset")
        return refs

    monkeypatch.setattr(utils.HfApi, "list_repo_refs", local_refs)
    assert utils.is_valid_version("v3.1.4") and not utils.is_valid_version("main")
    assert utils.get_safe_version(repo, "3.0") == "v3.0"
    assert utils.get_safe_version(repo, Version("3.2")) == "v3.1.4"
    with pytest.raises(utils.ForwardCompatibilityError, match="3.0"):
        utils.get_safe_version(repo, "2.1")
    refs.branches = []
    refs.tags = [SimpleNamespace(name="v2.1")]
    with pytest.raises(utils.BackwardCompatibilityError, match="convert_dataset_v21_to_v30"):
        utils.get_safe_version(repo, "3.0")
    with pytest.raises(utils.BackwardCompatibilityError, match=repo):
        utils.check_version_compatibility(repo, "2.1", "3.0")
    utils.check_version_compatibility(repo, Version("3.0"), Version("3.1"))
    refs.tags = []
    with pytest.raises(utils.RevisionNotFoundError, match="tagged"):
        utils.get_safe_version(repo, "3.0")
