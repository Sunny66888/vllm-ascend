# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

import vllm_ascend.ops  # noqa: F401
from vllm_ascend.attention import flashmla, mla_v1
from vllm_ascend.attention.mla_v1 import AscendMLAImpl
from vllm_ascend.quantization.utils import dspark_quant_cache_dtype


@pytest.mark.parametrize("dtype,recipe", [("int8", "Q_INT8_DYNAMIC_KV_INT8"), ("hif8", "Q_HIF8_DYNAMIC_KV_HIF8")])
def test_dense_draft_recipe_requires_matching_dtype_and_scale(dtype, recipe):
    name = "model.layers.93.self_attn"
    spec = SimpleNamespace(kv_cache_dtype=dtype)
    description = {"fa_quant_type": "FAKQuant", f"{name}.quant_type": recipe, f"{name}.fa_k.scale": "FAQuant"}
    draft = SimpleNamespace(quant_description=description, enable_fa_quant=True)
    assert dspark_quant_cache_dtype(spec, f"{name}.attn", draft) == dtype
    assert dspark_quant_cache_dtype(spec, "model.layers.94.self_attn.attn", draft) is None
    with pytest.raises(ValueError, match="FAKQuant"):
        dspark_quant_cache_dtype(spec, name, None)
    for other in ("QK_HIF8_PER_TENSOR", "Q_FP8_DYNAMIC_KV_FP8", None):
        description[f"{name}.quant_type"] = other
        with pytest.raises(ValueError, match="recipe"):
            dspark_quant_cache_dtype(spec, name, draft)
    description[f"{name}.quant_type"] = recipe
    del description[f"{name}.fa_k.scale"]
    with pytest.raises(ValueError, match="fa_k.scale"):
        dspark_quant_cache_dtype(spec, name, draft)


def test_legacy_fp8_selection_is_unchanged():
    draft = SimpleNamespace(quant_description={"fa_quant_type": "FAKQuant", "self_attn.fa_k.scale": "FAQuant"})
    for dtype in ("fp8", None):
        assert dspark_quant_cache_dtype(SimpleNamespace(kv_cache_dtype=dtype), "self_attn.attn", draft) is None


def _draft(mode):
    impl = AscendMLAImpl.__new__(AscendMLAImpl)
    parallel = SimpleNamespace(
        pipeline_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1
    )
    impl.__dict__.update(
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(dtype=torch.bfloat16), parallel_config=parallel),
        _is_k3_dspark_draft=True,
        quant_flashmla_mode=mode,
        fa_quant_layer=True,
        use_quant_flashmla=True,
        support_fp8_attention=mode == 0,
        dtype=torch.uint8 if mode == 0 else torch.int8,
        num_heads=12,
        num_heads_padded=16,
        head_padding=4,
        mlapo_num_heads=12,
        num_kv_heads=1,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        enable_kv_nz=False,
        use_pcp=False,
        use_dcp=False,
        sliding_window=None,
        use_mla_rope=False,
        kv_a_layernorm=lambda x: x * 2,
        W_UV=torch.empty(1),
        fak_descale_float=torch.tensor([0.25]),
        fak_descale_reciprocal=torch.tensor([4.0]),
        _quant_flashmla_writer_scales=None,
        _flashmla_writer_buffers=None,
    )
    return impl


@pytest.mark.parametrize("mode", [0, 2])
def test_quant_decode_gate(monkeypatch, mode):
    impl = _draft(mode)
    device = mla_v1.AscendDeviceType.A3 if mode == 2 else mla_v1.AscendDeviceType.A5
    monkeypatch.setattr(mla_v1, "get_ascend_device_type", lambda: device)
    monkeypatch.setattr(mla_v1, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: True))
    monkeypatch.setattr(mla_v1, "get_quant_flashmla_ops", lambda: (object(), object()))
    monkeypatch.setattr(mla_v1, "use_component_major_mla_pd_layout", lambda _: True)
    monkeypatch.setattr(mla_v1.torch_npu, "hifloat8", object(), raising=False)
    assert impl._can_use_quant_flashmla()
    assert impl._fused_preprocess_type() is None
    with monkeypatch.context() as mp:
        mp.setattr(mla_v1, "get_ascend_device_type", lambda: mla_v1.AscendDeviceType.A2)
        assert not impl._can_use_quant_flashmla()
    for attr in ("pipeline_parallel_size", "prefill_context_parallel_size", "decode_context_parallel_size"):
        setattr(impl.vllm_config.parallel_config, attr, 2)
        assert not impl._can_use_quant_flashmla()
        setattr(impl.vllm_config.parallel_config, attr, 1)
    impl._is_k3_dspark_draft = False
    assert not impl._can_use_quant_flashmla()
    impl._is_k3_dspark_draft = True
    impl.dtype = torch.float8_e4m3fn
    assert not impl._can_use_quant_flashmla()


@pytest.mark.parametrize("mode", [0, 2])
def test_context_and_decode_share_quantized_pages(monkeypatch, mode):
    impl = _draft(mode)
    impl._prepare_flashmla_writer_buffers()
    assert impl._flashmla_writer_buffers is None
    scales = impl._quant_flashmla_writer_scales
    impl.fak_descale_float.fill_(0.5)
    impl._prepare_flashmla_writer_buffers()
    assert impl._quant_flashmla_writer_scales is scales
    torch.testing.assert_close(scales[1], torch.full((512,), 2.0))
    hifloat8 = object()
    monkeypatch.setattr(mla_v1.torch_npu, "hifloat8", hifloat8, raising=False)

    def quantize(x, scale, offset, dtype, axis, div_mode):
        assert offset is None and axis == -1 and not div_mode
        assert dtype is (torch.int8 if mode == 2 else hifloat8)
        # Distinct byte pattern to catch numeric casts of the HiFloat8 payload.
        return (x * scale).to(torch.int8) if mode == 2 else (x * scale + 128).to(torch.uint8)

    def scatter(*, key, value, key_cache, value_cache, slot_mapping, cache_mode="Norm"):
        assert key.dtype == value.dtype == key_cache.dtype == value_cache.dtype == torch.int8
        assert cache_mode == ("PA_NZ" if mode == 2 else "Norm")
        for i, slot in enumerate(slot_mapping.tolist()):
            if slot < 0:
                continue
            block, offset = divmod(slot, 128)
            for source, cache in ((key, key_cache), (value, value_cache)):
                if mode == 2:
                    cache[block, 0, :, offset].copy_(source[i].view(-1, 32))
                else:
                    cache[block, offset].copy_(source[i])

    monkeypatch.setattr(mla_v1.torch_npu, "npu_quantize", quantize, raising=False)
    monkeypatch.setattr(mla_v1.torch_npu, "npu_scatter_pa_kv_cache", scatter, raising=False)
    monkeypatch.setattr(mla_v1.DeviceOperator, "reshape_and_cache", scatter, raising=False)
    if mode == 2:
        raw = torch.zeros(2 * (128 * 640 + 256), dtype=torch.int8)
        latent, rope, padding = raw.split((2 * 128 * 512, 2 * 128 * 64 * 2, 512))
        caches = (latent.view(2, 128, 1, 512), rope.view(torch.bfloat16).view(2, 128, 1, 64))
    else:
        raw = torch.zeros(2, 128 * 576 + 256, dtype=torch.uint8)
        padding = raw[:, -256:]
        caches = raw[:, :-256].view(2, 128, 1, 576).split((512, 64), dim=-1)
    rows = torch.arange(1, 5, dtype=torch.bfloat16).view(4, 1).expand(4, 576).clone()
    impl.exec_kv_prefill(rows[:2], None, None, caches, torch.tensor([127, -1]), return_bf16_kv=False)
    impl.exec_kv_decode(rows[2:], None, None, caches, torch.tensor([128, -1]))
    assert not padding.any()
    if mode == 2:
        latent, rope = mla_v1._int8_mla_cache_views(caches)
        assert latent.data_ptr() == raw.data_ptr() and rope.data_ptr() == caches[1].data_ptr()
        assert (latent[0, 0, :, 127] == 4).all() and (latent[1, 0, :, 0] == 12).all()
        assert (rope[0, 0, :, 127] == 1).all() and (rope[1, 0, :, 0] == 3).all()
        assert not latent[-1, 0, :, -1].any()
    else:
        assert (caches[0][0, 127] == 132).all() and (caches[0][1, 0] == 140).all()
        assert (caches[1][0, 127] == 129).all() and (caches[1][1, 0] == 131).all()
        assert not caches[0][-1, -1].any()


def test_int8_mla_rejects_interleaved_pages():
    raw = torch.empty(2, 128 * 640, dtype=torch.int8)
    latent, rope = raw.split((128 * 512, 128 * 64 * 2), dim=1)
    caches = (latent.view(2, 128, 1, 512), rope.view(torch.bfloat16).view(2, 128, 1, 64))
    with pytest.raises(ValueError, match="contiguous"):
        mla_v1._int8_mla_cache_views(caches)


@pytest.mark.parametrize("mode", [0, 2])
def test_decode_query_to_output_projection(monkeypatch, mode):
    impl = _draft(mode)
    latent = torch.full((2, 12, 512), 6.0, dtype=torch.bfloat16)
    rope = torch.full((2, 12, 64), 4.0, dtype=torch.bfloat16)
    impl._q_proj_and_k_up_proj = lambda _: (latent, rope)
    impl.exec_kv_decode = lambda *a, **kw: (None, None)
    hifloat8 = object()
    monkeypatch.setattr(mla_v1.torch_npu, "hifloat8", hifloat8, raising=False)

    def dynamic_quant(x, *, dst_type):
        assert dst_type is (torch.int8 if mode == 2 else hifloat8)
        expected = latent if mode == 2 else torch.cat((latent, 4 * rope), dim=-1)
        torch.testing.assert_close(x, expected)
        return (x / 2).to(impl.dtype), torch.full((2, 12), 2.0)

    monkeypatch.setattr(mla_v1.torch_npu, "npu_dynamic_quant", dynamic_quant)
    heads = 16 if mode == 2 else 12
    out = torch.arange(2 * heads, dtype=torch.bfloat16).view(2, heads, 1).expand(2, heads, 512)
    output = out if mode == 2 else out.transpose(0, 1).contiguous()
    adapter = SimpleNamespace(attention=MagicMock(return_value=(output, None)))
    flash = SimpleNamespace(
        adapter=adapter,
        slots=torch.arange(2),
        query=torch.empty(2, heads, 576, dtype=impl.dtype),
        block_table=None,
        cache_lens=None,
        cu=None,
        used_q=None,
        schedule=None,
        attn_mask=None,
    )
    meta = SimpleNamespace(
        num_decode_tokens=2,
        slot_mapping=torch.arange(2),
        decode=SimpleNamespace(cos=None, sin=None),
        external_flashmla=flash,
    )
    result = impl.mla_preprocess_decode(latent, latent, None, meta)
    cache = (
        (torch.empty(1, 128, 1, 512, dtype=torch.int8), torch.empty(1, 128, 1, 64, dtype=torch.bfloat16))
        if mode == 2
        else torch.empty(1, 128, 1, 576, dtype=torch.uint8)
    )
    impl._v_up_proj_batch_major = lambda x: x
    impl._v_up_proj = lambda x: x.transpose(0, 1)
    projected = impl._forward_external_flashmla(result, cache, meta)
    torch.testing.assert_close(projected, out[:, :12])
    (q, k), kwargs = adapter.attention.call_args
    assert q.dtype == k.dtype == impl.dtype and (q[:, :12, :512] == 3).all()
    assert kwargs["q_descale"].shape == (2, heads)
    assert (kwargs["q_descale"][:, :12] == 2).all()
    torch.testing.assert_close(kwargs["k_descale"], impl.fak_descale_float)
    if mode == 2:
        assert (kwargs["q_descale"][:, 12:] == 1).all() and not q[:, 12:].any()
        assert (kwargs["q_rope"][:, :12] == 8).all() and not kwargs["q_rope"][:, 12:].any()
        assert k.shape == (1, 1, 16, 128, 32) and kwargs["k_rope"].shape == (1, 1, 4, 128, 16)
    else:
        assert (q[..., 512:] == 8).all()
        assert "q_rope" not in kwargs and "k_rope" not in kwargs


@pytest.mark.parametrize("dtype,mode,capacity", [("int8", 2, 32), ("hif8", 0, 16)])
def test_draft_dtype_drives_backend_and_metadata_under_fp8_target(monkeypatch, dtype, mode, capacity):
    name = "model.layers.93.self_attn"
    layer_name = f"{name}.attn"
    recipe = "Q_INT8_DYNAMIC_KV_INT8" if mode == 2 else "Q_HIF8_DYNAMIC_KV_HIF8"
    draft_quant = SimpleNamespace(
        enable_fa_quant=True,
        quant_description={
            "fa_quant_type": "FAKQuant",
            f"{name}.quant_type": recipe,
            f"{name}.fa_k.scale": "FAQuant",
        },
    )
    spec = SimpleNamespace(
        method="dspark",
        kv_cache_dtype=dtype,
        num_speculative_tokens=capacity - 1,
        draft_model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="k3_dspark")),
    )
    config = SimpleNamespace(
        speculative_config=spec,
        compilation_config=SimpleNamespace(static_forward_context={}),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            runner_type="generate",
            max_model_len=4096,
            hf_text_config=SimpleNamespace(qk_rope_head_dim=64),
            hf_config=SimpleNamespace(model_type="kimi_k31"),
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            pcp_shard_decode_requests=False,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=2, enable_chunked_prefill=True),
        cache_config=SimpleNamespace(cache_dtype="fp8", block_size=1536),
    )
    device = mla_v1.AscendDeviceType.A3 if mode == 2 else mla_v1.AscendDeviceType.A5
    monkeypatch.setattr(mla_v1, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(mla_v1, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: mode == 0))
    monkeypatch.setattr(mla_v1, "get_ascend_device_type", lambda: device)
    monkeypatch.setattr(mla_v1, "get_ascend_config", lambda: SimpleNamespace(enable_kv_nz=False))
    monkeypatch.setattr(mla_v1, "backends", SimpleNamespace(model_tag="dspark_head"))
    monkeypatch.setattr(mla_v1, "enabling_mlapo", lambda _: True)
    monkeypatch.setattr(mla_v1, "use_component_major_mla_pd_layout", lambda _: True)
    monkeypatch.setattr(mla_v1, "is_dcp_enabled", lambda: False)
    monkeypatch.setattr(
        mla_v1, "kv_cache_dtype_str_to_dtype", lambda key, _: {"int8": torch.int8, "hif8": torch.uint8}[key]
    )
    monkeypatch.setattr(mla_v1.torch_npu, "hifloat8", object(), raising=False)
    for module in (mla_v1, flashmla):
        monkeypatch.setattr(module, "get_quant_flashmla_ops", lambda: (MagicMock(), MagicMock()))
    impl = AscendMLAImpl(
        num_heads=12,
        head_size=512,
        scale=0.125,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype=dtype,
        logits_soft_cap=None,
        attn_type="decoder",
        kv_sharing_target_layer_name=None,
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        qk_head_dim=192,
        v_head_dim=128,
        rotary_emb=None,
        q_b_proj=None,
        kv_b_proj=None,
        o_proj=None,
        layer_name=layer_name,
        layer_quant_config=draft_quant,
    )
    assert impl.use_flashmla and impl.use_quant_flashmla and not impl.enable_mlapo
    assert impl.quant_flashmla_mode == mode
    config.compilation_config.static_forward_context[layer_name] = SimpleNamespace(impl=impl)

    def init_base(self, *args):
        self.model_config = config.model_config
        self.device = torch.device("cpu")

    monkeypatch.setattr(mla_v1.MLACommonMetadataBuilder, "__init__", init_base)
    monkeypatch.setattr(mla_v1, "AttentionMaskBuilder", MagicMock())
    monkeypatch.setattr(mla_v1, "logger", MagicMock())
    builder = mla_v1.AscendMLAMetadataBuilder(None, [layer_name], config, torch.device("cpu"))
    assert builder.decode_threshold == capacity
    for adapter in builder.flashmla_state.adapters.values():
        assert adapter.config.quant_mode == mode
        assert adapter.config.num_heads == (16 if mode == 2 else 12)
        assert adapter.config.q_dtype == impl.dtype
    spec.num_speculative_tokens = capacity
    with pytest.raises(ValueError, match="decode_threshold"):
        mla_v1.AscendMLAMetadataBuilder(None, [layer_name], config, torch.device("cpu"))
