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

# Modified from https://github.com/huggingface/diffusers/blob/main/tests/hooks/test_hooks.py

import gc
import unittest

import torch

from flagscale.runner.utils import logger
from flagscale.transformations.hook import ModelHook, ModuleHookRegistry


class DummyBlock(torch.nn.Module):
    def __init__(self, in_features: int, hidden_features: int, out_features: int) -> None:
        super().__init__()

        self.proj_in = torch.nn.Linear(in_features, hidden_features)
        self.activation = torch.nn.ReLU()
        self.proj_out = torch.nn.Linear(hidden_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj_in(x)
        x = self.activation(x)
        x = self.proj_out(x)
        return x


class DummyModel(torch.nn.Module):
    def __init__(
        self, in_features: int, hidden_features: int, out_features: int, num_layers: int
    ) -> None:
        super().__init__()

        self.linear_1 = torch.nn.Linear(in_features, hidden_features)
        self.activation = torch.nn.ReLU()
        self.blocks = torch.nn.ModuleList(
            [
                DummyBlock(hidden_features, hidden_features, hidden_features)
                for _ in range(num_layers)
            ]
        )
        self.linear_2 = torch.nn.Linear(hidden_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear_1(x)
        x = self.activation(x)
        for block in self.blocks:
            x = block(x)
        x = self.linear_2(x)
        return x


class AddHook(ModelHook):
    def __init__(self, value: int):
        super().__init__()
        self.value = value

    def pre_forward(self, module: torch.nn.Module, *args, **kwargs):
        logger.debug("AddHook pre_forward")
        args = ((x + self.value) if torch.is_tensor(x) else x for x in args)
        return args, kwargs

    def post_forward(self, module, output):
        logger.debug("AddHook post_forward")
        return output


class MultiplyHook(ModelHook):
    def __init__(self, value: int):
        super().__init__()
        self.value = value

    def pre_forward(self, module, *args, **kwargs):
        logger.debug("MultiplyHook pre_forward")
        args = ((x * self.value) if torch.is_tensor(x) else x for x in args)
        return args, kwargs

    def post_forward(self, module, output):
        logger.debug("MultiplyHook post_forward")
        return output

    def __repr__(self):
        return f"MultiplyHook(value={self.value})"


class StatefulAddHook(ModelHook):
    _is_stateful = True

    def __init__(self, value: int):
        super().__init__()
        self.value = value
        self.increment = 0

    def pre_forward(self, module, *args, **kwargs):
        logger.debug("StatefulAddHook pre_forward")
        add_value = self.value + self.increment
        self.increment += 1
        args = ((x + add_value) if torch.is_tensor(x) else x for x in args)
        return args, kwargs

    def reset_state(self, module):
        self.increment = 0


class SkipLayerHook(ModelHook):
    def __init__(self, skip_layer: bool):
        super().__init__()
        self.skip_layer = skip_layer

    def pre_forward(self, module, *args, **kwargs):
        logger.debug("SkipLayerHook pre_forward")
        return args, kwargs

    def custom_forward(self, module, *args, **kwargs):
        logger.debug("SkipLayerHook new_forward")
        if self.skip_layer:
            return args[0]
        return self.fn_ref.original_forward(*args, **kwargs)

    def post_forward(self, module, output):
        logger.debug("SkipLayerHook post_forward")
        return output


class HookTests(unittest.TestCase):
    in_features = 4
    hidden_features = 8
    out_features = 4
    num_layers = 2

    def setUp(self):
        self.model = DummyModel(
            self.in_features, self.hidden_features, self.out_features, self.num_layers
        )

    def tearDown(self):
        super().tearDown()

        del self.model
        gc.collect()

    def get_generator(self):
        return torch.manual_seed(42)

    def test_hook_registry(self):
        registry = ModuleHookRegistry.get_or_create_registry(self.model)
        registry.register_hook(AddHook(1), "add_hook")
        registry.register_hook(MultiplyHook(2), "multiply_hook")

        registry_repr = repr(registry)
        expected_repr = "ModuleHookRegistry(\n  (0) add_hook - AddHook\n  (1) multiply_hook - MultiplyHook(value=2)\n)"

        self.assertEqual(len(registry._hooks), 2)
        self.assertEqual(registry._order, ["add_hook", "multiply_hook"])
        self.assertEqual(registry_repr, expected_repr)

        registry.remove_hook("add_hook")

        self.assertEqual(len(registry._hooks), 1)
        self.assertEqual(registry._order, ["multiply_hook"])

    def test_inference(self):
        registry = ModuleHookRegistry.get_or_create_registry(self.model)
        registry.register_hook(AddHook(1), "add_hook")
        registry.register_hook(MultiplyHook(2), "multiply_hook")

        input = torch.randn(1, 4, generator=self.get_generator())
        output1 = self.model(input).mean().item()

        registry.remove_hook("multiply_hook")
        new_input = input * 2
        output2 = self.model(new_input).mean().item()

        registry.remove_hook("add_hook")
        new_input = input * 2 + 1
        output3 = self.model(new_input).mean().item()

        self.assertAlmostEqual(output1, output2, places=5)
        self.assertAlmostEqual(output1, output3, places=5)
        self.assertAlmostEqual(output2, output3, places=5)

    def test_skip_layer_hook(self):
        registry = ModuleHookRegistry.get_or_create_registry(self.model)
        registry.register_hook(SkipLayerHook(skip_layer=True), "skip_layer_hook")

        input = torch.zeros(1, 4)
        output = self.model(input).mean().item()
        self.assertEqual(output, 0.0)

        registry.remove_hook("skip_layer_hook")
        registry.register_hook(SkipLayerHook(skip_layer=False), "skip_layer_hook")
        output = self.model(input).mean().item()
        self.assertNotEqual(output, 0.0)

    def test_remove_hook_before_custom_forward_hook(self):
        x = torch.randn(1, 4, generator=self.get_generator())
        baseline = self.model(x).clone()

        registry = ModuleHookRegistry.get_or_create_registry(self.model)
        registry.register_hook(AddHook(1), "add_hook")
        registry.register_hook(SkipLayerHook(skip_layer=True), "skip_layer_hook")

        # Removing the earlier hook must preserve SkipLayerHook's custom_forward
        registry.remove_hook("add_hook")
        self.assertTrue(torch.equal(self.model(x), x))

        # Removing SkipLayerHook afterwards must restore the original forward, not add_hook
        registry.remove_hook("skip_layer_hook")
        self.assertTrue(torch.allclose(self.model(x), baseline))

        # And when custom_forward delegates to original_forward, removing an earlier hook
        # must splice it out of original_forward as well
        registry.register_hook(AddHook(1), "add_hook")
        registry.register_hook(SkipLayerHook(skip_layer=False), "skip_layer_hook")
        registry.remove_hook("add_hook")
        self.assertTrue(torch.allclose(self.model(x), baseline))

    def test_remove_hook_recursive_when_absent_on_parent(self):
        parent_registry = ModuleHookRegistry.get_or_create_registry(self.model)
        child_registries = [
            ModuleHookRegistry.get_or_create_registry(block) for block in self.model.blocks
        ]
        for child_reg in child_registries:
            child_reg.register_hook(AddHook(1), "child_hook")

        parent_registry.remove_hook("child_hook", recursive=True)

        for child_reg in child_registries:
            self.assertIsNone(child_reg.get_hook("child_hook"))

    def test_set_state_scope_visits_nested_submodules_once(self):
        calls: list[tuple[str, str | None]] = []

        class RecordingHook(ModelHook):
            def __init__(self, tag: str):
                super().__init__()
                self.tag = tag

            def set_state_scope(self, name: str | None = None) -> None:
                calls.append((self.tag, name))

        root_reg = ModuleHookRegistry.get_or_create_registry(self.model)
        block_reg = ModuleHookRegistry.get_or_create_registry(self.model.blocks[0])
        leaf_reg = ModuleHookRegistry.get_or_create_registry(self.model.blocks[0].proj_in)

        root_reg.register_hook(RecordingHook("root"), "rec")
        block_reg.register_hook(RecordingHook("block"), "rec")
        leaf_reg.register_hook(RecordingHook("leaf"), "rec")

        root_reg.set_state_scope("scope_a")

        self.assertEqual(calls, [("root", "scope_a"), ("block", "scope_a"), ("leaf", "scope_a")])
