# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch


def test_transform_configuration_keeps_pairs_and_ignores_disabled_weights():
    from flagscale.train.datasets.transforms import (
        ImageTransformConfig,
        ImageTransforms,
        ImageTransformsConfig,
        RandomSubsetApply,
        SharpnessJitter,
        make_transform_from_config,
    )

    image = torch.linspace(0, 1, 3 * 8 * 12).reshape(3, 8, 12)
    torch.testing.assert_close(ImageTransforms(ImageTransformsConfig())(image), image)
    transforms = ImageTransforms(
        ImageTransformsConfig(
            enable=True,
            tfs={
                "no_change": ImageTransformConfig(
                    type="SharpnessJitter", kwargs={"sharpness": (1.0, 1.0)}
                ),
                "identity": ImageTransformConfig(),
                "ignore": ImageTransformConfig(weight=0, type="invalid"),
            },
        )
    )
    torch.testing.assert_close(transforms(image), image)
    assert len(transforms.tf.selected_transforms) == 2
    pair = RandomSubsetApply([lambda x, y: (x + 1, y - 1), lambda x, y: (2 * x, 2 * y)])
    assert pair(1, 5) == (4, 8)
    with pytest.raises(ValueError):
        RandomSubsetApply([torch.neg], p=[1.0, 1.0])
    for value in [-1, (2, 1)]:
        with pytest.raises(ValueError):
            SharpnessJitter(value)
    with pytest.raises(ValueError):
        make_transform_from_config(ImageTransformConfig(type="invalid"))
