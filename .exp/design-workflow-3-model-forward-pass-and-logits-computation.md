# Workflow 3: Model Forward Pass and Logits Computation

## Overview

The \"Model Forward Pass and Logits Computation\" workflow performs the core inference step of propagating input token sequences through the Grok-1 decoder-only transformer model to produce logits over the vocabulary. This is essential for tasks like next-token prediction, loss computation in evaluation, or integration into custom loops beyond simple generation.

Key characteristics:
- **Inputs**: Tokenized sequences `[batch, seq_len]` (int32), initialized model parameters/state, optional KV memory cache for autoregressive efficiency, sequence lengths (for partial computation).
- **Outputs**: Logits `[batch, seq_len, vocab_size=131072]` (bfloat16), updated KV memory.
- **Entry Points**: `runners.ModelRunner.logits_fn` (Haiku-transformed for param application and pjit-sharded execution) or direct `model.LanguageModel.__call__`.
- **Distributed**: Executed on multi-device mesh with data parallelism (batch sharding) and model parallelism (weight sharding via expert/attention parallelism).
- **Efficiency Features**: KV caching avoids full recompute; bfloat16 precision; optional 8-bit weight quantization; activation sharding.

The computation follows the standard autoregressive transformer flow but with Grok-1 specifics: 64 layers, embedding dim 6144, GQA (48 query / 8 KV heads, head dim 128), RoPE positions, RMSNorm, MoE FFN (8 experts, top-2 routing, SwiGLU), shared input/output embeddings.

From codebase analysis (`model.py`, `runners.py`):
- Model defined via Haiku modules for JIT compatibility.
- Forward pass handles padding masks, causal attention, and position tracking via KV step counters.
- Sharding rules ensure balanced load; shard_map used in MoE and quantized matmuls for custom parallelism.

## Components

### ModelRunner (runners.py)
Orchestrates setup:
- Initializes JAX mesh (local/global configs for data/model axes).
- Defines `logits_fn = hk.transform(lambda tokens: model(tokens)[0])` for logits-only output.
- Integrates with checkpoint loading and param sharding.

### LanguageModel (model.py)
Top-level Haiku module:
- **Embedding**: `InOutEmbed` lookups token embeddings (sharded), scales by `embedding_multiplier_scale`.
- **Transformer Stack**: Applies 64 `DecoderLayer`s with input mask for padding.
- **Final Processing**: RMSNorm on output hidden states; `InOutEmbed.decode` projects to logits (tied weights, scaled).
- Handles `length` param for computing logits only at specified positions (e.g., last token in generation).
- Returns `LanguageModelOutput(logits, model_state=Memory(layers=KVMemory))`.

### Transformer (model.py)
- Loops over layers, propagating causal mask (tril) and padding mask.
- Initializes/ updates per-layer KV memory.
- Outputs final hidden states and full memory.

### DecoderLayer (model.py)
Pre-norm (with post-norms in code):
- **Attention Block**: `RMSNorm` -> `MHABlock` (self-attn) -> `RMSNorm` -> residual add.
- **FFN Block**: `RMSNorm` -> `MoELayer` (if experts >1) or `DenseBlock` -> `RMSNorm` -> residual add.
- Supports layer-specific sharding constraints.

### MultiHeadAttention / MHABlock (model.py)
- Projections: Q (48 heads), KV (8 heads) via sharded `Linear`.
- RoPE application on Q/K.
- KV cache update via dynamic slice (or shard_map for distributed).
- Scaled dot-product attention with causal mask, softmax in fp32, tanh scaling.
- Output projection sharded over model/data.
- GQA reduces KV compute.

### MoELayer (model.py)
- **Router**: Linear to expert logits (sharded over data), softmax probs, top-k=2 selection.
- **Dispatch**: Tiles inputs, vmaps expert FFNs, uses shard_map (`moe_slow_matmul1` and `moe_slow_matmul2`) for matmuls with one-hot expert selection and psum for combine.
- **Dequantization**: Within shard_map functions, replaces direct `weight * scales` with `rescale_quantized_weight(weight, scales)`, which checks shapes, reshapes mismatched axes (inserting (s, w//s) for weight and (s,1) for scales where s=scales_dim >1 and w%s==0), performs mul on expanded, reshapes back. Enables shards < 8 experts.
- **Experts**: SwiGLU (`gelu(linear_v) * linear` then linear_1).
- Supports quantized weights in matmuls with flexible sharding support.

### Supporting
- **RMSNorm**: Custom impl with optional sharding, fp32 internal compute.
- **Memory**: List of per-layer `KVMemory(k, v [B, max_len, kv_heads, head_dim], step [B])`.
- **Linear / QuantizedWeight8bit**: Sharded linears with dequant on-the-fly via `rescale_quantized_weight` replacing direct mul in shard_map, supporting flexible broadcasting for sharding configs where weight.shape[1] % scales.shape[1] == 0.
- **Partition Rules**: Explicit specs e.g., attn weights (`data`, `model`), MoE experts replicated or sharded.

## High-Level Sequence Diagram

```mermaid
sequenceDiagram
    participant I as Input Tokens [B, T]
    participant E as InOutEmbed (Embed)
    participant T as Transformer (64 Layers)
    participant F as Final RMSNorm + LM Head
    participant O as Output Logits [B, T, V] + Memory
    participant KV as KV Cache (optional)

    Note over I,O: Sharded execution via pjit/mesh
    I->>E: lookup embeddings [B, T, 6144]
    E->>T: embeddings + causal/pad masks
    Note over T,KV: Update KV per layer if provided
    loop 64 Decoder Layers
        T->>T: RMSNorm -> GQA Self-Attn (RoPE, causal) -> res-add -> RMSNorm
        T->>T: RMSNorm -> MoE (top-2/8 experts, SwiGLU with `rescale_quantized_weight` for flexible quantized dequant) -> res-add -> RMSNorm
    Note over T: Updated to support fewer model shards than experts via tensor reshape in shard_map matmuls
    end
    T->>F: final hidden states [B, T, 6144]
    F->>O: norm -> project to vocab logits
    KV->>O: updated memory (if input provided)
```

## Decoder Layer Detail Sequence Diagram

```mermaid
sequenceDiagram
    participant In as Layer Input hidden
    participant N1 as RMSNorm (pre-attn)
    participant A as MultiHeadAttention
    participant N2 as RMSNorm (post-attn)
    participant R1 as Residual Add 1
    participant N3 as RMSNorm (pre-ffn)
    participant M as MoELayer
    participant N4 as RMSNorm (post-ffn)
    participant R2 as Residual Add 2
    participant Out as Layer Output

    In->>N1: normalize
    N1->>A: compute QKV proj, RoPE, attn weights (causal mask), softmax, output proj, update layer KV cache
    A->>N2: normalize attn output
    N2->>R1: attn + input residual
    R1->>N3: normalize
    N3->>M: route (top-2 experts), dispatch to experts (SwiGLU FFN via shard_map matmuls with `rescale_quantized_weight` for quantized dequant under variable model sharding), weighted sum
    Note over M: New function adds reshape logic for scales broadcasting when shapes mismatch (e.g., fewer shards than experts)
    M->>N4: normalize ffn output
    N4->>R2: ffn + attn residual
    R2->>Out: updated hidden + layer memory
```

## Sharding and Parallelism

- **Mesh**: Hybrid (local: data x model, global replication).
- **Params**: Sharded e.g., embedding/positional over data/model; attn Q/K/V over data/model; MoE experts over model with data replication.
- **Activations**: Optional sharding over model axis to reduce memory.
- **KV Cache**: Sharded over data (batch) and model axes.
- **MoE Parallelism**: shard_map over experts for dispatch and reduce (psum).
- **Compilation**: `pjit` with in/out sharding specs derived from partition rules and shapes.

## Optimizations and Trade-offs

- **Precision**: bfloat16 for forward pass; fp32 for router/attention softmax stability.
- **Quantization**: 8-bit weights (`QuantizedWeight8bit`) dequantized during linear ops and MoE matmuls via `rescale_quantized_weight` in custom shard_map mul, automatically handling broadcasting mismatches (e.g., when fewer model shards than experts) through tensor reshaping, preserving original behavior when compatible.
- **Caching**: KV memory supports incremental updates; `step` tracks position for RoPE and masking.
- **Masking**: Causal tril + padding; memory mask for cache length.
- **Trade-offs**: Simplified MoE (no capacity factor enforcement, inefficient dispatch) prioritizes correctness over speed; requires multiple GPUs (e.g., 8+) due to model size (314B params).
- **Extensibility**: Can integrate with custom training (add loss via logits vs targets) or fine-tuning loops.

This design enables scalable inference validation on open-weights Grok-1, serving as foundation for further optimizations like expert parallelism or fused kernels.