# SPDX-License-Identifier: Apache-2.0
"""ulysses_comm_quantization: validation and the per-request switch."""

import unittest
from types import SimpleNamespace

from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.layers.attention.ulysses_fp8_exchange import (
    request_comm_quantization,
    request_wants_fp8_exchange,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    set_forward_context,
)


class TestUlyssesCommQuantization(unittest.TestCase):
    def test_values(self):
        SamplingParams(prompt="p")
        SamplingParams(prompt="p", ulysses_comm_quantization="fp8")
        SamplingParams(prompt="p", ulysses_comm_quantization="fp8", quality="high")
        SamplingParams(prompt="p", ulysses_comm_quantization="int8")
        SamplingParams(prompt="p", ulysses_comm_quantization="int8", quality="high")
        with self.assertRaises(ValueError):
            SamplingParams(prompt="p", ulysses_comm_quantization="int4")
        with self.assertRaises(ValueError):
            SamplingParams(prompt="p", ulysses_comm_quantization="fp8", quality="exact")
        with self.assertRaises(ValueError):
            SamplingParams(
                prompt="p", ulysses_comm_quantization="int8", quality="exact"
            )

    def test_request_switch(self):
        self.assertIsNone(request_comm_quantization())
        self.assertFalse(request_wants_fp8_exchange())
        for value, wanted_fp8 in ((None, False), ("fp8", True), ("int8", False)):
            batch = SimpleNamespace(
                sampling_params=SimpleNamespace(ulysses_comm_quantization=value)
            )
            with set_forward_context(0, None, forward_batch=batch):
                self.assertEqual(request_comm_quantization(), value)
                self.assertEqual(request_wants_fp8_exchange(), wanted_fp8)
        with set_forward_context(0, None):
            self.assertIsNone(request_comm_quantization())
            self.assertFalse(request_wants_fp8_exchange())


if __name__ == "__main__":
    unittest.main()
