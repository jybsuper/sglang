"""Decoder SWA bounded replay: the rows the late layers run (whole extends for
requests that read prompt rows) and how DP ranks learn each other's. CPU only."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.kernels.ops.attention.dsv4.attn_metadata_kernels import (
    late_layer_tail_layout,
)
from sglang.kernels.ops.quantization.mxfp8_amd_gfx95 import Mxfp8Activation
from sglang.srt.layers.attention import deepseek_v4_backend
from sglang.srt.layers.attention.deepseek_v4_backend import (
    SWA_WINDOW,
    DeepseekV4AttnBackend,
    late_layer_whole_extend,
)
from sglang.srt.model_executor import forward_batch_info
from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig, PhaseConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.models.deepseek_common import decoder_swa_bounded_replay
from sglang.srt.models.deepseek_common.decoder_swa_bounded_replay import (
    late_layer_dp_counts,
)
from sglang.srt.models.deepseek_v4 import DeepseekV4Model
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

CPU = torch.device("cpu")


def _batch(extend_lens, starts=None, capture=CaptureHiddenMode.NULL):
    return SimpleNamespace(
        extend_seq_lens_cpu=extend_lens,
        extend_logprob_start_lens_cpu=starts,
        return_logprob=starts is not None,
        capture_hidden_mode=capture,
    )


class TestWholeExtendRequests(CustomTestCase):
    def test_any_prompt_logprob_reads_the_whole_extend(self):
        # Inside the last window too, and in a prompt shorter than a window:
        # those rows would otherwise get the window floor.
        batch = _batch([300, 300, 300, 50], starts=[0, 300, 300 - SWA_WINDOW, 0])
        whole = late_layer_whole_extend(batch, dspark=False)
        self.assertEqual(whole, [True, False, True, True])


class TestWholeExtendLayout(CustomTestCase):
    def test_other_requests_match_the_window_layout(self):
        extend_lens, seq_lens = [200, 300, 50], [300, 600, 50]
        token_indices, tail_lens, floor = late_layer_tail_layout(
            extend_lens_cpu=extend_lens,
            seq_lens_cpu=seq_lens,
            tail_len=SWA_WINDOW,
            device=CPU,
            whole_extend=[False, True, False],
        )
        base_indices, base_lens, base_floor = late_layer_tail_layout(
            extend_lens_cpu=extend_lens,
            seq_lens_cpu=seq_lens,
            tail_len=SWA_WINDOW,
            device=CPU,
        )
        self.assertEqual(tail_lens, [128, 300, 50])
        self.assertEqual(base_lens, [128, 128, 50])
        # The first and last requests keep the window layout row for row.
        torch.testing.assert_close(token_indices[:128], base_indices[:128])
        torch.testing.assert_close(floor[:128], base_floor[:128])
        torch.testing.assert_close(token_indices[428:], base_indices[256:])
        torch.testing.assert_close(floor[428:], base_floor[256:])
        # The whole request: every row of its extend, each with its plain window
        # (a floor a window below the extend start).
        torch.testing.assert_close(token_indices[128:428], torch.arange(200, 500))
        expected = torch.full((300,), 600 - 300 - SWA_WINDOW, dtype=torch.int32)
        torch.testing.assert_close(floor[128:428], expected)

    def test_short_whole_extend_keeps_its_plain_window(self):
        # A chunk shorter than a window is floored one window back otherwise.
        _, tail_lens, floor = late_layer_tail_layout(
            extend_lens_cpu=[40],
            seq_lens_cpu=[300],
            tail_len=SWA_WINDOW,
            device=CPU,
            whole_extend=[True],
        )
        self.assertEqual(tail_lens, [40])
        expected = torch.full((40,), 300 - 40 - SWA_WINDOW, dtype=torch.int32)
        torch.testing.assert_close(floor, expected)


class TestLoRATailRows(CustomTestCase):
    def test_decoder_replay_requires_compatible_lora_routing(self):
        from sglang.srt.arg_groups.deepseek_v4_hook import (
            validate_deepseek_v41_features,
        )
        from sglang.srt.server_args import ServerArgs

        def check(**kwargs):
            args = ServerArgs(
                model_path="dummy",
                enable_decoder_swa_bounded_replay=True,
                cuda_graph_config=CudaGraphConfig(prefill=PhaseConfig()),
                **kwargs,
            )
            args._model_config = SimpleNamespace(
                hf_config=SimpleNamespace(model_type="deepseek_v41")
            )
            validate_deepseek_v41_features(args)

        with patch(
            "sglang.srt.arg_groups.deepseek_v4_hook.get_platform",
            return_value=SimpleNamespace(is_cuda=True, is_hip=False),
        ):
            for lora in (
                dict(enable_lora=True),
                dict(lora_paths=["adapter=/tmp/adapter"]),
            ):
                with self.subTest(**lora):
                    check(lora_backend="triton_v2", **lora)
                    with self.assertRaisesRegex(ValueError, "triton_v2"):
                        check(lora_backend="triton", **lora)
                    with self.assertRaisesRegex(ValueError, "LoRA with prefill CP"):
                        check(lora_backend="triton_v2", enable_prefill_cp=True, **lora)
                    with self.assertRaisesRegex(ValueError, "encoder.*LoRA"):
                        check(enable_encoder_swa_bounded_replay=True, **lora)

    def test_tail_switches_after_source_kv_and_restores_on_error(self):
        from sglang.srt.configs.deepseek_v4 import DeepSeekV4Config
        from sglang.srt.lora.backend.triton_v2_backend import TritonV2LoRABackend
        from sglang.srt.models import deepseek_v4

        # Each request drops its first row, so taking a prefix would misroute.
        n = SWA_WINDOW + 1
        ids = torch.arange(2 * n)
        rows = ids.view(2, n)[:, 1:].flatten()
        backend = TritonV2LoRABackend(2, CPU)
        full = backend.batch_info = backend._new_batch(2, len(ids))
        full.num_tokens = len(ids)
        full.token_slots[:n] = 0
        full.token_slots[n:] = 1
        runner = backend.runner
        runner.bind_token_slots(full.token_slots, full.num_tokens)
        original = runner.raw_route()
        runner.workspace.routes[()] = {}

        attn = MagicMock()
        attn.model_runner.lora_manager.lora_backend = backend
        attn.tail_forward_metadata.late_layer_tail = deepseek_v4_backend.LateLayerTail(
            token_indices=rows,
            positions=rows,
            extend_seq_lens=torch.tensor([SWA_WINDOW] * 2),
            extend_seq_lens_cpu=[SWA_WINDOW] * 2,
            swa_out_cache_loc=rows,
        )
        attn.write_tail_source_kv.side_effect = lambda **kw: self.assertIs(
            runner.raw_route(), original
        )

        def late_layer(*, input_ids, **kwargs):
            self.assertFalse(runner.workspace.routes)
            torch.testing.assert_close(input_ids, rows)
            expected = full.token_slots[rows]
            torch.testing.assert_close(runner.raw_route().token_slots, expected)
            self.assertEqual(backend.batch_info.num_tokens, len(rows))
            torch.testing.assert_close(backend.batch_info.token_slots, expected)
            runner.workspace.routes[()] = {}
            raise RuntimeError("late layer")

        config = DeepSeekV4Config(
            architectures=["DeepseekV4ForCausalLM"],
            quantization_config={},
            rope_scaling={},
            compress_ratios=[1],
            engram_layer_ids=[],
            engram_num_embeddings=[],
            model_type="deepseek_v41",
            num_hidden_layers=1,
            kv_source_layer_ids=[0],
            index_source_layer_ids=[0],
            hc_pre_from_prev_sublayer=True,
        )
        layer = MagicMock(engram=None, forward_hc_pre_from_prev=late_layer)
        pp = SimpleNamespace(world_size=1, is_first_rank=False, is_last_rank=False)
        batch = _batch([n, n])
        batch.forward_mode = ForwardMode.EXTEND
        with (
            get_context().override_server_args(
                enable_lora=True, enable_decoder_swa_bounded_replay=True
            ),
            get_parallel().override(pp_group=pp),
            patch.object(deepseek_v4, "make_pp_layers", return_value=([layer], 0, 1)),
            patch.multiple(deepseek_v4, _is_cuda=False, _is_hip=False, _is_npu=False),
            patch.object(deepseek_v4, "get_attn_backend", return_value=attn),
            patch.object(deepseek_v4, "is_cp_active", return_value=False),
            patch.object(deepseek_v4, "check_cuda_graph_backend", return_value=True),
            patch.object(deepseek_v4.mhc, "combine", return_value=ids),
            self.assertRaisesRegex(RuntimeError, "late layer"),
        ):
            DeepseekV4Model(config)._forward_impl(
                ids, ids, batch, None, {"hidden_states": ids[:, None, None]}
            )
        attn.write_tail_source_kv.assert_called_once()
        self.assertIs(backend.batch_info, full)
        self.assertFalse(runner.workspace.routes)
        torch.testing.assert_close(runner.raw_route().token_slots, full.token_slots)


class TestPrefillGraphTailCapacity(CustomTestCase):
    """The backend's graph check and the DP vote's view of it agree: no DP rank
    replays the prefill graph while another runs the step eagerly."""

    def _backend(self, capacity):
        backend = object.__new__(DeepseekV4AttnBackend)
        backend.enable_decoder_swa_bounded_replay = True
        backend._prefill_graph_tail_capacity = lambda: capacity
        backend.model_runner = SimpleNamespace(spec_algorithm=SpeculativeAlgorithm.NONE)
        return backend

    def test_lora_tail_variant_uses_live_rows_and_requires_capture(self):
        from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
            PrefillCudaGraphRunner,
        )
        from sglang.srt.model_executor.runner.shape_key import ShapeKey

        runner = object.__new__(PrefillCudaGraphRunner)
        runner.model_runner = SimpleNamespace(attn_backend=self._backend(4096))
        runner._capture_chunked_prefix = False
        full = ShapeKey(4096)
        small = ShapeKey(4096, attention_variant="swa_tail:512")
        runner.attn_metadata_buffers = {full: object(), small: object()}

        def key(lens, starts=None, capture=CaptureHiddenMode.NULL):
            batch = _batch(lens, starts, capture)
            batch.forward_mode = ForwardMode.EXTEND
            return runner._shape_key(4096, batch)

        self.assertEqual(key([3255]), full)
        runner._capture_small_tail = True
        self.assertEqual(key([800] * 4), small)
        self.assertEqual(key([800] * 4 + [1]), full)
        self.assertEqual(key([3255], starts=[0]), full)
        self.assertEqual(key([3255], capture=CaptureHiddenMode.FULL), full)
        self.assertEqual(key([3255]), small)
        del runner.attn_metadata_buffers[small]
        self.assertEqual(key([3255]), full)

    def test_tail_variants_refresh_their_own_metadata_on_shared_buffers(self):
        backend = self._backend(4096)
        backend.encoder_row_floor = None
        backend.low_ratios = ()
        backend._bcg_tail_metadata = {}
        backend._bcg_tail_buffers = None
        backend.token_to_kv_pool = SimpleNamespace(
            request_window=None, translate_loc_from_full_to_swa=lambda loc: loc
        )
        backend._prefill_graph_context_width = lambda batch: 4096

        def metadata(*args, **kwargs):
            return deepseek_v4_backend.DSV4Metadata(MagicMock(), None)

        backend._build_forward_metadata = metadata
        backend.init_forward_metadata_prefill = metadata

        def batch(n):
            fb = _batch([n])
            fb.forward_mode = ForwardMode.EXTEND
            fb.positions = torch.arange(4096)
            fb.out_cache_loc = fb.positions + 1
            fb.seq_lens = fb.seq_lens_cpu = torch.tensor([n])
            fb.req_pool_indices = torch.tensor([0])
            return fb

        capture = backend.init_forward_metadata_for_breakable_cuda_graph_capture
        replay = backend.prepare_forward_metadata_for_breakable_cuda_graph_replay
        full = capture(batch(4096))
        small = capture(batch(4096), tail_rows=512)
        held = backend.tail_forward_metadata
        first = held.late_layer_tail.token_indices
        replay(full, batch(3255))
        self.assertEqual(
            backend.tail_forward_metadata.late_layer_tail.token_indices.numel(), 4096
        )
        replay(small, batch(3100))
        self.assertIs(backend.tail_forward_metadata, held)
        tail = held.late_layer_tail
        self.assertEqual(tail.token_indices.data_ptr(), first.data_ptr())
        self.assertEqual(tail.token_indices.numel(), 512)
        self.assertEqual(tail.token_indices[SWA_WINDOW - 1], 3099)
        self.assertTrue((tail.scatter_indices[SWA_WINDOW:] == 4096).all())
        self.assertTrue((tail.swa_out_cache_loc[SWA_WINDOW:] == 0).all())

    def _both(
        self, extend_lens, capacity, starts=None, full=False, prefix=None, resets=None
    ):
        """prefix: cached prefix per request. A hit whose SWA window this step
        resets (resets, default all) reaches the forward batch with its last
        window of the prefix folded in front of its extend, as the worker's
        fold_encoder_swa_replay builds it after the vote."""
        hidden = CaptureHiddenMode.FULL if full else CaptureHiddenMode.NULL
        prefix = prefix or [0] * len(extend_lens)
        resets = resets if resets is not None else [True] * len(extend_lens)
        replay = [min(p, SWA_WINDOW) if r else 0 for p, r in zip(prefix, resets)]
        forward_batch = _batch(
            [n + r for n, r in zip(extend_lens, replay)],
            None if starts is None else [s + r for s, r in zip(starts, replay)],
            capture=hidden,
        )
        forward_batch.seq_lens_cpu = torch.tensor([400] * len(extend_lens))
        schedule_batch = SimpleNamespace(
            extend_lens=extend_lens,
            extend_logprob_start_lens=starts,
            return_logprob=starts is not None,
            reqs=[SimpleNamespace(return_hidden_states_mode=hidden)] * len(extend_lens),
            forward_mode=ForwardMode.EXTEND,
            prefix_lens=prefix,
            encoder_swa_reset=resets,
        )
        backend = self._backend(capacity)
        with (
            patch.object(
                deepseek_v4_backend, "_prefill_graph_max_seq_len", return_value=16384
            ),
            patch.object(
                deepseek_v4_backend,
                "get_server_return_hidden_states_mode",
                return_value=CaptureHiddenMode.NULL,
            ),
        ):
            can_run = backend.can_run_prefill_cuda_graph(forward_batch)
            vote = backend.vote_prefill_cuda_graph(schedule_batch)
        self.assertEqual(can_run, vote)
        return vote

    def test_whole_extend_counts_against_the_tail_block(self):
        self.assertTrue(self._both([300, 300], capacity=256))
        # A prompt-logprob request's tail no longer fits: run the step eagerly.
        self.assertFalse(self._both([300, 300], 256, starts=[0, 300]))
        self.assertTrue(self._both([300, 300], 428, starts=[0, 300]))
        self.assertFalse(self._both([300], 256, full=True))

    def test_folded_replay_rows_count_against_the_tail_block(self):
        # Prompt-logprob hits on a 1024-token prefix: their 250-row extends fit
        # a 512-row block, but the folded extends (each hit's 128 replay rows in
        # front) do not. Every rank must see that at vote time.
        hits = dict(starts=[0, 0], prefix=[1024, 1024])
        self.assertFalse(self._both([250, 250], 512, **hits))
        self.assertTrue(self._both([250, 250], 756, **hits))
        # Requests that keep their window fold nothing.
        self.assertTrue(self._both([250, 250], 512, resets=[False, False], **hits))
        # Without prompt readers a tail stays one window, folded or not.
        self.assertTrue(self._both([2, 2], 256, prefix=[1024, 1024]))

    def test_graph_vote_keeps_replay_with_its_request(self):
        # Only the first request needs its whole extend for prompt logprobs.
        # Replay on the second request still leaves just one SWA window there.
        batch = dict(starts=[0, 250], prefix=[1024, 1024])
        self.assertTrue(self._both([250, 250], 384, resets=[False, True], **batch))
        self.assertFalse(self._both([250, 250], 384, resets=[True, False], **batch))


class TestTailReadersCheck(CustomTestCase):
    def _check(self, batch, tail_lens, dspark=False):
        model = SimpleNamespace(dspark_layers_to_capture=[1] if dspark else None)
        tail = SimpleNamespace(extend_seq_lens_cpu=tail_lens)
        DeepseekV4Model._check_late_layer_tail_readers(model, batch, tail)

    def test_tail_missing_rows_raises(self):
        with self.assertRaises(ValueError):
            self._check(_batch([300], starts=[0]), [128])
        with self.assertRaises(ValueError):
            self._check(_batch([300], capture=CaptureHiddenMode.FULL), [128])


class TestLateLayerRowsUnderDpAttention(CustomTestCase):
    """A rank replaying the prefill graph never runs the model's late-layer code,
    so its eager peers learn its late-layer rows before the forward."""

    def setUp(self):
        override = get_context().override_server_args(
            tp_size=2,
            attn_dp_size=2,
            cuda_graph_config=CudaGraphConfig(prefill=PhaseConfig(bs=[])),
        )
        override.install()
        self.addCleanup(override.restore)

    def _dp_rank(self, rank):
        return get_parallel().override(
            attn_tp_size=1,
            attn_dp_size=2,
            attn_dp_rank=rank,
            tp_group=SimpleNamespace(cpu_group=None),
        )

    def test_rows_are_exchanged_before_the_forward(self):
        # Rank 0 prefills 300 rows; rank 1 is idle.
        n = 300
        fb = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            input_ids=torch.arange(n),
            req_pool_indices=torch.tensor([1]),
            seq_lens=torch.tensor([n]),
            out_cache_loc=torch.arange(n),
            seq_lens_sum=n,
            positions=torch.arange(n),
            seq_lens_cpu=torch.tensor([n]),
            extend_num_tokens=n,
            extend_seq_lens=torch.tensor([n]),
            extend_seq_lens_cpu=[n],
            extend_prefix_lens_cpu=[0],
            is_extend_in_batch=True,
        )
        fb.init_mlp_sync_metadata(
            SimpleNamespace(
                global_num_tokens=[n, 0],
                global_num_tokens_for_logprob=[1, 0],
                dp_spec_prefill_coordination_applied=False,
                draft_global_num_tokens=None,
                can_run_decode_cuda_graph=False,
                can_run_dp_draft_cuda_graph=False,
            ),
            CPU,
        )
        backend = object.__new__(DeepseekV4AttnBackend)
        backend.enable_decoder_swa_bounded_replay = True
        backend.model_runner = SimpleNamespace(spec_algorithm=SpeculativeAlgorithm.NONE)
        backend.get_cpu_graph_seq_len_fill_value = lambda: 1
        runner = MagicMock(attn_backend=backend, is_draft_worker=False)
        runner.attn_tp_sequence_sharded.return_value = False

        def idle_peer(out, local, group):
            # The idle peer has no tail rows and permits replay.
            out.copy_(torch.cat([local, local.new_tensor([0, 1])]))

        with (
            self._dp_rank(0),
            # CPU runners have no driver to pin the synced token counts with.
            patch.object(forward_batch_info, "_is_cpu", True),
            patch.object(
                forward_batch_info, "all_gather_single", side_effect=idle_peer
            ),
        ):
            fb.prepare_mlp_sync_batch(runner)
        self.assertEqual(fb.global_late_layer_num_tokens_cpu, [SWA_WINDOW, 0])

        for rank, local_rows in ((0, SWA_WINDOW), (1, 0)):
            with (
                self.subTest(rank=rank),
                self._dp_rank(rank),
                patch.object(
                    decoder_swa_bounded_replay,
                    "all_gather_single",
                    side_effect=AssertionError("a collective inside the forward"),
                ),
            ):
                counts = late_layer_dp_counts(fb, local_rows, in_graph=False)
            self.assertEqual(counts, [SWA_WINDOW, 0])


class TestDSV4LateLayerTailLowRatioRows(CustomTestCase):
    """An eager low-ratio break inside the prefill graph's late-layer tail must read
    the hoisted rows of the tail, not rows rebuilt from the whole extend."""

    def _run(self, hoisted_req, hoisted_pos, positions, q_lora=None):
        backend = object.__new__(deepseek_v4_backend.DeepseekV4AttnBackend)
        backend.tail_source_kv_layer_id = None
        backend.forward_metadata = SimpleNamespace(
            low_ratio_req_indices=hoisted_req, low_ratio_pos_i64=hoisted_pos
        )
        backend._low_ratio_compress = MagicMock()
        backend._low_ratio_index_topk = MagicMock()
        # Two requests extend 4 and 6 tokens; the tail keeps their last 2 and 3.
        forward_batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            encoder_swa_replay=False,
            req_pool_indices=torch.tensor([7, 9]),
            extend_seq_lens=torch.tensor([4, 6]),
        )
        layer = SimpleNamespace(layer_id=21, compressor=object(), indexer=object())
        with (
            patch.object(deepseek_v4_backend, "dsa_use_prefill_cp", return_value=False),
            patch.object(
                deepseek_v4_backend.DeepseekV4AttnBackend,
                "_low_ratio_in_prefill_graph",
                return_value=False,
            ),
        ):
            backend.forward_low_ratio_sources(
                layer=layer,
                x=torch.zeros(positions.shape[0], 4),
                q_lora=torch.zeros(positions.shape[0], 4) if q_lora is None else q_lora,
                positions=positions,
                forward_batch=forward_batch,
            )
        compress_args = backend._low_ratio_compress.call_args.args
        index_args = backend._low_ratio_index_topk.call_args.args
        self.index_q_lora = index_args[2]
        return compress_args[2], compress_args[3], index_args[3], index_args[4]

    def test_dp_padding_cuts_a_quantized_q_lora_by_rows(self):
        """HIP's quantized q_lora raises a TypeError on a plain slice; DP padding past the
        hoisted rows must cut it field by field."""
        q_lora = Mxfp8Activation(
            q=torch.arange(320).view(5, 64), scale=torch.arange(10).view(5, 2)
        )
        positions = torch.tensor([2, 3, 3, 0, 0])
        self._run(torch.tensor([7, 7, 9]), torch.tensor([2, 3, 3]), positions, q_lora)
        self.assertTrue(torch.equal(self.index_q_lora.q, q_lora.q[:3]))
        self.assertTrue(torch.equal(self.index_q_lora.scale, q_lora.scale[:3]))


if __name__ == "__main__":
    unittest.main()
