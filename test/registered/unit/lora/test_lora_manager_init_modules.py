# Copyright 2023-2026 SGLang Team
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
# ==============================================================================

"""LoRA attachment and target-validation contracts."""

import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.lora import lora_manager as lora_manager_module
from sglang.srt.lora.lora import LoRAAdapter
from sglang.srt.lora.lora_config import LoRAConfig, get_normalized_target_modules
from sglang.srt.lora.lora_manager import LoRAManager
from sglang.srt.lora.lora_registry import LoRARef
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# A VL model whose vision tower nests under `layers.<i>.` just like the decoder,
# so get_layer_id() resolves both to layer 0 and only should_apply_lora can tell
# them apart.
LANGUAGE_QKV = "language_model.model.layers.0.mixer.qkv_proj"
VISION_QKV = "vision_model.encoder.layers.0.attn.attn.qkv_proj"
LANGUAGE_EMBED_TOKENS = "language_model.model.embed_tokens"


class _TiedEmbedding(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.org_vocab_size = 8
        self.embedding_dim = 4
        self.weight = torch.nn.Parameter(torch.randn(8, 4))


class _ParallelLMHead(torch.nn.Module):
    def __init__(
        self,
        num_embeddings,
        embedding_dim,
        params_dtype,
        org_num_embeddings,
    ):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.empty(num_embeddings, embedding_dim, dtype=params_dtype)
        )


class TestTiedLMHeadLoRA(CustomTestCase):
    def test_tied_head_gets_independent_wrapper_with_shared_base_weight(self):
        """An lm_head-only adapter must survive tied input/output embeddings."""
        model = torch.nn.Module()
        tied_embedding = _TiedEmbedding()
        model.embed_tokens = tied_embedding
        model.lm_head = tied_embedding

        manager = LoRAManager.__new__(LoRAManager)
        manager.base_model = model
        manager.base_hf_config = SimpleNamespace(num_hidden_layers=0)
        manager.target_modules = {"lm_head"}
        wrapped_lm_head = object()

        inkling_module = types.ModuleType("sglang.srt.models.inkling_common.dense_mlp")
        inkling_module.InklingBatchDenseMLP = type("InklingBatchDenseMLP", (), {})

        with (
            patch.object(lora_manager_module, "ParallelLMHead", _ParallelLMHead),
            patch.object(
                manager, "set_lora_module", return_value=wrapped_lm_head
            ) as set_lora_module,
            patch.dict(
                sys.modules,
                {"sglang.srt.models.inkling_common.dense_mlp": inkling_module},
            ),
        ):
            manager.init_lora_modules()

        self.assertIsNot(model.lm_head, model.embed_tokens)
        self.assertIs(model.lm_head.weight, model.embed_tokens.weight)
        self.assertIs(manager.lm_head_module, wrapped_lm_head)
        set_lora_module.assert_called_once_with("lm_head", model.lm_head)


class TestShouldApplyLoRAGate(CustomTestCase):
    """init_lora_modules wraps only modules that should_apply_lora admits."""

    @staticmethod
    def _manager(modules, target_modules):
        manager = LoRAManager.__new__(LoRAManager)
        manager.base_model = SimpleNamespace(
            named_modules=lambda: modules,
            should_apply_lora=lambda name: name.startswith(
                "language_model.model.layers."
            ),
        )
        manager.base_hf_config = SimpleNamespace(num_hidden_layers=1)
        manager.target_modules = target_modules
        return manager

    def test_vision_tower_module_sharing_a_target_name_is_skipped(self):
        """The vision tower's qkv_proj is skipped while the decoder's is wrapped,
        and the gate stays below the embed_tokens / lm_head handling, which sits
        outside the gated prefix and must still be wrapped."""
        embed_tokens = VocabParallelEmbedding.__new__(VocabParallelEmbedding)
        manager = self._manager(
            modules=[
                (LANGUAGE_QKV, torch.nn.Module()),
                (VISION_QKV, torch.nn.Module()),
                (LANGUAGE_EMBED_TOKENS, embed_tokens),
            ],
            target_modules={"qkv_proj", "embed_tokens"},
        )

        with patch.object(manager, "set_lora_module", side_effect=lambda name, _: name):
            manager.init_lora_modules()

        self.assertEqual(list(manager.lora_modules[0]), [LANGUAGE_QKV])
        self.assertEqual(manager.embed_tokens_module, LANGUAGE_EMBED_TOKENS)


class TestMoEOuterLayout(CustomTestCase):
    @staticmethod
    def _manager(shared=None):
        from sglang.srt.runtime_context import get_context, get_parallel

        model = torch.nn.Linear(8, 8)
        model.config = SimpleNamespace(
            num_hidden_layers=1, vocab_size=8, hidden_size=8, n_routed_experts=4
        )
        with (
            get_context().override_server_args(
                experts_shared_outer_loras=shared
            ) as args,
            get_parallel().override(tp_rank=0),
        ):
            return LoRAManager(
                model,
                model.config,
                2,
                None,
                torch.float32,
                args,
                lora_backend="triton_v2",
                max_lora_rank=2,
                target_modules={"gate_up_proj", "down_proj"},
            )

    def test_preload_checks_explicit_layout_before_wrapping(self):
        for shared, key, shape in (
            (False, "experts.gate_up_proj.lora_A", (1, 4, 8)),
            (True, "experts.0.down_proj.lora_B", (8, 2)),
        ):

            def preload(manager, paths):
                layer = SimpleNamespace(
                    weights={f"mlp.{key}.weight": torch.ones(shape)}
                )
                manager.configs = {}
                manager.loras = {"id": SimpleNamespace(uid="id", layers=[layer])}

            with (
                patch.object(LoRAManager, "init_lora_adapters", preload),
                patch.object(LoRAManager, "init_lora_modules", side_effect=self.fail),
                self.assertRaisesRegex(RuntimeError, "shared-outer"),
            ):
                self._manager(shared)

    def test_pool_rejects_incompatible_expert_factors_before_registration(self):
        manager = self._manager()
        ref = LoRARef("id", "test", "test", False)
        config = dict(peft_type="LORA", r=2, lora_alpha=2, target_modules="all-linear")

        def load(key, shape):
            weights = {
                f"layers.0.mlp.{key}.weight": torch.ones(shape),
                "layers.0.mlp.shared_experts.down_proj.lora_B.weight": torch.ones(8, 2),
            }
            return manager.load_lora_adapter_from_tensors(ref, weights, config)

        def reject(key, shape, reason):
            result = load(key, shape)
            self.assertFalse(result.success)
            self.assertIn(reason, result.error_message)
            self.assertFalse(manager.loras or manager.configs or manager.lora_refs)

        for shared, key, shape in (
            (False, "experts.gate_proj.lora_A", (1, 2, 8)),
            (False, "experts.down_proj.lora_B", (1, 8, 2)),
            (True, "experts.gate_proj.lora_A", (4, 2, 8)),
            (True, "experts.0.down_proj.lora_B", (8, 2)),
        ):
            manager.memory_pool.experts_shared_outer_loras = shared
            reject(key, shape, "shared-outer")

        manager.memory_pool.experts_shared_outer_loras = False
        reject("experts.gate_proj.lora_A", (3, 2, 8), "expert dimension")
        reject("experts.down_proj.lora_B", (5, 8, 2), "expert dimension")
        reject("experts.4.down_proj.lora_B", (8, 2), "expert ID 4")
        # Numbered weights can target a subset of experts.
        self.assertTrue(load("experts.3.down_proj.lora_B", (8, 2)).success)
        manager.init_lora_adapters()

        manager.memory_pool.experts_shared_outer_loras = True
        reject("experts.-1.gate_proj.lora_B", (4, 2), "expert ID -1")
        reject("experts.7.down_proj.lora_A", (2, 4), "expert ID 7")
        for key, shape in (
            ("experts.gate_proj.lora_B", (1, 4, 2)),
            ("experts.down_proj.lora_A", (3, 2, 4)),
            ("experts.gate_proj.lora_A", (2, 8)),
            ("experts.gate_proj.lora_B", (4, 2)),
            ("experts.down_proj.lora_A", (2, 4)),
            ("experts.down_proj.lora_B", (8, 2)),
        ):
            reject(key, shape, "expert dimension")

        # Retry the same ID with a full inner factor and a singleton outer factor.
        self.assertTrue(load("experts.down_proj.lora_A", (4, 2, 4)).success)
        manager.init_lora_adapters()
        self.assertTrue(load("experts.down_proj.lora_B", (1, 8, 2)).success)

        # A down-only CLI selects dense projections, leaving routed experts unused.
        manager.init_lora_adapters()
        manager.target_modules.remove("gate_up_proj")
        manager.memory_pool.experts_shared_outer_loras = False
        reject("experts.down_proj.lora_B", (8, 2), "expert dimension")
        self.assertTrue(load("experts.gate_proj.lora_A", (2, 8)).success)
        manager.init_lora_adapters()
        self.assertTrue(load("experts.down_proj.lora_B", (1, 8, 2)).success)


class TestDeepSeekV41Targets(CustomTestCase):
    def test_main_attention_excludes_indexer_and_compressor(self):
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.lora.utils import auto_detect_lora_target_modules

        cfg = SimpleNamespace(model_type="deepseek_v41", num_hidden_layers=1)
        leaves = ["wq_a", "wkv", "wq_b", "wo_a", "wo_b"]
        targets = {f"self_attn.{leaf}" for leaf in leaves}
        miles = [f"layers.*.attn.{leaf}" for leaf in leaves]
        paths = targets | {
            "self_attn.indexer.wq_b",
            "self_attn.indexer.weights_proj",
            "self_attn.compressor.wkv",
            "vision.blocks.0.attn.qkv_proj",
        }
        model = SimpleNamespace(
            config=cfg,
            named_modules=lambda: [(name, LinearBase(1, 1)) for name in paths],
        )
        self.assertEqual(auto_detect_lora_target_modules(model), targets)
        self.assertEqual(get_normalized_target_modules(leaves, cfg), targets)
        self.assertEqual(get_normalized_target_modules(miles, cfg), targets)
        self.assertEqual(get_normalized_target_modules(["wq_b"]), {"indexer.wq_b"})
        with self.assertRaisesRegex(ValueError, "Unsupported DeepSeek"):
            get_normalized_target_modules(["indexer.wq_b"], cfg)

        adapter = LoRAAdapter(
            uid="v41",
            config=LoRAConfig.from_dict(
                dict(peft_type="LORA", r=2, lora_alpha=2, target_modules=miles)
            ),
            base_hf_config=cfg,
            load_config=None,
            lora_backend=None,
        )
        adapter.initialize_weights_from_tensors(
            {"layers.0.attn.wq_b.lora_A.weight": torch.ones(2, 8)}
        )
        self.assertIn(
            "layers.0.self_attn.wq_b.lora_A.weight", adapter.layers[0].weights
        )

    def test_compressor_targets_and_stacking(self):
        from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Compressor
        from sglang.srt.lora.layers import get_lora_layer
        from sglang.srt.lora.mem_pool import LoRAMemoryPool
        from sglang.srt.lora.utils import auto_detect_lora_target_modules
        from sglang.srt.runtime_context import get_parallel

        model = torch.nn.Module()
        model.config = SimpleNamespace(
            model_type="deepseek_v41",
            num_hidden_layers=2,
            hidden_size=8,
            head_dim=4,
            num_attention_heads=2,
        )
        model.layers = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
        for layer, ratio in zip(model.layers, (2, 1)):
            layer.self_attn = torch.nn.Module()
            layer.self_attn.compressor = DeepseekV41Compressor(
                8, 4, ratio, 1e-6, fused_compress=True
            )
        kv, gate, fused = "compressor.wkv", "compressor.wgate", "compressor.wkv_gate"
        self.assertEqual(auto_detect_lora_target_modules(model), {kv, gate, fused})
        modules = [
            {name: get_lora_layer(layer.get_submodule(name), None)}
            for layer, name in zip(
                model.layers, ("self_attn." + fused, "self_attn." + kv)
            )
        ]
        config = LoRAConfig.from_dict(
            dict(peft_type="LORA", r=2, lora_alpha=2, target_modules="all-linear")
        )
        a, b = torch.ones(2, 8), torch.ones(4, 2)
        weights = {
            "layers.0.attn.compressor.wkv.lora_A.weight": a,
            "layers.0.attn.compressor.wkv.lora_B.weight": b,
            "layers.0.attn.compressor.wgate.lora_A.default.weight": 2 * a,
            "layers.0.attn.compressor.wgate.lora_B.default.weight": 2 * b,
            "layers.1.attn.compressor.wkv.lora_A.weight": 3 * a,
            "layers.1.attn.compressor.wkv.lora_B.weight": 3 * b,
        }
        for missing in ("A", "B"):
            bad = weights.copy()
            del bad[f"layers.0.attn.compressor.wgate.lora_{missing}.default.weight"]
            with self.assertRaisesRegex(ValueError, f"Missing LoRA {missing}"):
                LoRAAdapter(
                    "c", config, model.config, None, None
                ).initialize_weights_from_tensors(bad)

        adapter = LoRAAdapter("c", config, model.config, None, None, base_model=model)
        adapter.initialize_weights_from_tensors(weights)
        # An all-linear adapter must respect the CLI even when C2 is fused.
        for targets in ([kv], [gate], [kv, gate]):
            with get_parallel().override(tp_size=1, tp_rank=0, attn_tp_size=1):
                pool = LoRAMemoryPool(
                    base_hf_config=model.config,
                    max_device_loras=1,
                    dtype=torch.float32,
                    max_lora_rank=2,
                    target_modules=get_normalized_target_modules(targets, model.config),
                    base_model=model,
                    eviction_policy="lru",
                    lora_added_tokens_size=0,
                    lora_layer_ids=[0, 1],
                    has_embed_tokens_lora=False,
                    has_lm_head_lora=False,
                    strict_loading=True,
                )
            active = [modules[0], modules[1] if kv in targets else {}]

            def load():
                pool.load_lora_weight_to_buffer("c", 0, adapter, active, None, None)

            if len(targets) == 1:
                with self.assertRaisesRegex(ValueError, "skipped"):
                    load()
                pool.strict_loading = False
            load()
            for buffers, factor in ((pool.A_buffer, a), (pool.B_buffer, b)):
                expected = torch.cat(
                    (factor * (kv in targets), 2 * factor * (gate in targets))
                )
                torch.testing.assert_close(buffers[fused][0][0], expected)
                self.assertIsNone(buffers[fused][1])
                if kv in targets:
                    self.assertIsNone(buffers[kv][0])
                    torch.testing.assert_close(buffers[kv][1][0], 3 * factor)
                if gate in targets:
                    self.assertEqual(buffers[gate], [None, None])


class TestAttentionGateTargets(CustomTestCase):
    def test_attention_gate_is_explicit_and_never_stacked_with_mlp(self):
        """The attention gate used to become gate_up_proj, colliding with MLP LoRA."""
        self.assertEqual(get_normalized_target_modules(["gate_proj"]), {"gate_up_proj"})
        self.assertEqual(
            get_normalized_target_modules(
                ["model.layers.0.self_attn.gate_proj", "mlp.gate_proj"]
            ),
            {"self_attn.gate_proj", "gate_up_proj"},
        )
        prefix = "base_model.model.model.layers.0."
        attn_key = prefix + "self_attn.gate_proj.lora_A.weight"
        mlp_key = prefix + "mlp.gate_proj.lora_A.weight"
        up_key = prefix + "mlp.up_proj.lora_A.weight"
        attn, gate, up = [torch.full((2, 8), x) for x in (1.0, 2.0, 3.0)]
        adapter = LoRAAdapter(
            uid="gate",
            config=LoRAConfig.from_dict(
                dict(
                    peft_type="LORA",
                    r=2,
                    lora_alpha=2,
                    target_modules=["self_attn.gate_proj", "gate_proj", "up_proj"],
                )
            ),
            base_hf_config=SimpleNamespace(num_hidden_layers=1),
            load_config=None,
            lora_backend=None,
        )
        adapter.initialize_weights_from_tensors(
            {attn_key: attn, mlp_key: gate, up_key: up}
        )
        weights = adapter.layers[0].weights
        self.assertEqual(
            set(weights), {attn_key, mlp_key.replace("gate_proj", "gate_up_proj")}
        )
        torch.testing.assert_close(weights[attn_key], attn)
        torch.testing.assert_close(
            weights[mlp_key.replace("gate_proj", "gate_up_proj")], torch.cat((gate, up))
        )


if __name__ == "__main__":
    unittest.main()
