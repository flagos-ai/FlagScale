# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Validate LLaVA any-resolution tiling and image-feature geometry."""

import torch

from flagscale.models.megatron.llava_onevision.clip_vit_model import get_num_image_embeddings
from flagscale.models.megatron.llava_onevision.llava_onevision_model import (
    get_anyres_image_grid_shape,
    select_best_resolution,
    unpad_image,
)


def test_anyres_candidate_selection_preserves_pixels_and_avoids_excess_padding():
    # Both candidates retain the same 400x200 source, so prefer the smaller canvas.
    assert select_best_resolution((400, 200), [(400, 400), (800, 400)]) == (400, 400)
    # Equal effective area is decided by the candidate with less wasted area.
    assert select_best_resolution((400, 200), [(800, 400), (800, 800)]) == (800, 400)


def test_anyres_resolution_string_and_explicit_candidates_produce_patch_grids():
    # Image is wider than 1x1 through 2x3 tiles at 224-pixel patches.
    pinpoints = "[(1x1)-(2x3)]"
    assert get_anyres_image_grid_shape((300, 200), pinpoints, 224) == (2, 1)
    assert get_anyres_image_grid_shape((300, 200), [(224, 224), (448, 224)], 224) == (2, 1)


def test_unpadding_removes_only_letterbox_rows_or_columns():
    rows = torch.arange(1 * 8 * 4).reshape(1, 8, 4)
    horizontal_source = unpad_image(rows, (6, 3))
    assert horizontal_source.shape == (1, 2, 4)
    torch.testing.assert_close(horizontal_source, rows[:, 3:5, :])

    columns = torch.arange(1 * 4 * 8).reshape(1, 4, 8)
    vertical_source = unpad_image(columns, (2, 4))
    assert vertical_source.shape == (1, 4, 2)
    torch.testing.assert_close(vertical_source, columns[:, :, 3:5])


def test_image_embedding_count_accounts_for_class_token_and_tile_count():
    assert get_num_image_embeddings(336, 448, 14, False, 1) == 24 * 32 + 1
    assert get_num_image_embeddings(336, 448, 14, True, 8) == 24 * 32
