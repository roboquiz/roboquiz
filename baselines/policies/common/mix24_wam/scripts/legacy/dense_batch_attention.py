"""Ampere-safe dense attention for homogeneous multi-sample Cosmos packs.

Cosmos normally represents a local batch as one concatenated variable-length
sequence.  Its varlen training kernel is not available in our A800 runtime,
while the existing fallback is only correct for one sample.  For a batch whose
samples have identical packed geometry, reshape the two packed streams back to
an ordinary batch dimension and use the supported dense cuDNN attention path.
"""
from __future__ import annotations

import torch


def _equal_mode_lengths(pack, mode: str, sample_count: int) -> list[int]:
    if "split_lens" in pack and "attn_modes" in pack:
        lengths = [int(length) for length, item_mode in zip(pack["split_lens"], pack["attn_modes"])
                   if item_mode == mode]
    else:
        # Tensor-parallel input redistribution intentionally retains compact
        # SequencePack metadata but may omit the original Python lists.
        prefix = "causal" if mode == "causal" else "full"
        length = int(pack[f"max_{prefix}_len"])
        real_rows = int(pack[f"_num_{prefix}_tokens"])
        if real_rows != sample_count * length:
            raise ValueError(
                f"dense packed-batch fallback found non-uniform {mode} geometry: "
                f"real_rows={real_rows}, samples={sample_count}, max_len={length}"
            )
        lengths = [length] * sample_count
    if len(lengths) != sample_count:
        raise ValueError(
            f"dense packed-batch fallback requires one {mode} split per sample; "
            f"got {len(lengths)} splits for {sample_count} samples"
        )
    if len(set(lengths)) != 1:
        raise ValueError(
            f"dense packed-batch fallback requires identical {mode} lengths; got {lengths}. "
            "Use the task-homogeneous batch sampler."
        )
    return lengths


def _batched_real_rows(stream: torch.Tensor, lengths: list[int]) -> tuple[torch.Tensor, int]:
    real_rows = sum(lengths)
    if stream.shape[0] < real_rows:
        raise ValueError(f"packed stream has {stream.shape[0]} rows, expected at least {real_rows}")
    return stream[:real_rows].reshape(len(lengths), lengths[0], *stream.shape[1:]), real_rows


def _restore_stream(batch: torch.Tensor, template: torch.Tensor, real_rows: int) -> torch.Tensor:
    flat = batch.reshape(real_rows, *batch.shape[2:])
    if real_rows == template.shape[0]:
        return flat
    # Alignment/CUDA-graph padding belongs to no real sample.  Keeping its
    # output zero also keeps it out of projection and MLP weight gradients.
    return torch.cat((flat, template.new_zeros(template.shape[0] - real_rows, *flat.shape[1:])))


def patch_cosmos_dense_batched_attention() -> bool:
    """Install a dense, mathematically sample-isolated multi-sample path."""
    from cosmos_framework.model.attention.masks import CausalType
    from cosmos_framework.model.generator.mot import attention as module
    from cosmos_framework.data.generator.sequence_packing.runtime import (
        from_mode_splits,
        get_all_seq,
        get_causal_seq_padded,
        get_full_only_seq_padded,
    )

    if getattr(module, "_unify_dense_batched_patched", False):
        return True
    original = module.two_way_attention

    def dense_batched_two_way(
        packed_query_states,
        packed_key_states,
        packed_value_states,
        packed_key_states_normalized=None,
        flex_block_mask=None,
        flex_backend=None,
    ):
        sample_count = packed_query_states["sample_offsets"].shape[0] - 1
        if sample_count <= 1:
            return original(
                packed_query_states,
                packed_key_states,
                packed_value_states,
                packed_key_states_normalized=packed_key_states_normalized,
                flex_block_mask=flex_block_mask,
                flex_backend=flex_backend,
            )
        if flex_block_mask is not None or flex_backend is not None:
            raise ValueError("dense packed-batch fallback does not support multiview FlexAttention")

        causal_lengths = _equal_mode_lengths(packed_query_states, "causal", sample_count)
        full_lengths = _equal_mode_lengths(packed_query_states, "full", sample_count)
        sample_lengths = [causal + full for causal, full in zip(causal_lengths, full_lengths)]

        causal_q_flat, _, _ = get_causal_seq_padded(packed_query_states)
        causal_k_flat, _, _ = get_causal_seq_padded(packed_key_states)
        causal_v_flat, _, _ = get_causal_seq_padded(packed_value_states)
        causal_q, causal_real = _batched_real_rows(causal_q_flat, causal_lengths)
        causal_k, _ = _batched_real_rows(causal_k_flat, causal_lengths)
        causal_v, _ = _batched_real_rows(causal_v_flat, causal_lengths)
        causal_out = module.attention(
            causal_q,
            causal_k,
            causal_v,
            is_causal=True,
            causal_type=CausalType.DontCare,
        ).flatten(-2, -1)

        normalized = packed_key_states_normalized or packed_key_states
        full_q_flat, _, _ = get_full_only_seq_padded(packed_query_states)
        full_q, full_real = _batched_real_rows(full_q_flat, full_lengths)
        sample_k_flat = get_all_seq(normalized)
        sample_v_flat = get_all_seq(packed_value_states)
        sample_k, _ = _batched_real_rows(sample_k_flat, sample_lengths)
        sample_v, _ = _batched_real_rows(sample_v_flat, sample_lengths)
        full_out = module.attention(full_q, sample_k, sample_v).flatten(-2, -1)

        return from_mode_splits(
            _restore_stream(causal_out, causal_q_flat, causal_real),
            _restore_stream(full_out, full_q_flat, full_real),
            packed_query_states,
        )

    module.two_way_attention = dense_batched_two_way
    module._unify_dense_batched_patched = True
    return True
