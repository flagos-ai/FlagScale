# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
# Adapted from KERV (MIT, Copyright (c) 2025 PineTreeWss).

"""Capture only the fixed-shape OpenVLA image encoder, outside KV mutation."""

import torch


class VisionReplay:
    """One graph per loaded policy. Changed inputs use the eager implementation."""

    def __init__(self, backbone, stats):
        self.forward = backbone.forward
        self.stats = stats
        self.graph = None
        self.disabled = False

    def __call__(self, pixel_values):
        runtime = getattr(torch, "musa", None)
        if (
            self.disabled
            or self.forward.__self__.training
            or torch.is_grad_enabled()
            or pixel_values.device.type != "musa"
            or pixel_values.dtype != torch.bfloat16
            or not hasattr(runtime, "MUSAGraph")
            or not hasattr(runtime, "graph")
        ):
            return self.forward(pixel_values)
        if self.graph is None:
            expected = self.forward(pixel_values)
            self._capture(runtime, pixel_values, expected)
            return expected
        if (
            self.inputs.shape != pixel_values.shape
            or self.inputs.device != pixel_values.device
            or self.inputs.dtype != pixel_values.dtype
        ):
            return self.forward(pixel_values)
        self.inputs.copy_(pixel_values)
        self.graph.replay()
        self.stats["vision_replays"] += 1
        # A later image must never overwrite a feature tensor held by the caller.
        return self.output.clone()

    def _capture(self, runtime, image, expected):
        inputs = image.clone()
        stream = runtime.Stream(device=image.device)
        current = runtime.current_stream(image.device)
        stream.wait_stream(current)
        with runtime.stream(stream):
            for _ in range(2):
                self.forward(inputs)
        stream.synchronize()
        graph = runtime.MUSAGraph()
        with runtime.graph(graph, stream=stream):
            output = self.forward(inputs)
        current.wait_stream(stream)
        graph.replay()
        if not torch.equal(output, expected):
            self.disabled = True
            self.stats["vision_fallback"] = "Captured visual features differ from eager execution"
            return
        self.inputs = inputs
        self.output = output
        self.graph = graph
        self.stats["vision_captures"] += 1
