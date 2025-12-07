# Workflow Design: 1 - Grok-1 Inference and Sampling

## Overview

The \"Grok-1 Inference and Sampling\" workflow provides the machinery to load the Grok-1 model's 314 billion parameters from a checkpoint, initialize the decoder-only transformer architecture with Mixture-of-Experts (MoE) layers and Grouped Query Attention (GQA), set up distributed sharding across GPUs using JAX meshes and PJIT, tokenize prompts with SentencePiece, and generate text autoregressively. Sampling incorporates temperature-controlled softmax, nucleus (top-p) filtering for diversity control, and top-k logging. The design emphasizes correctness for validation, supporting batched multi-request handling via a generator that manages KV caches per request slot, padding for variable lengths, and efficient decode steps post-prefill.

Key inputs: Checkpoint in `./checkpoints/ckpt-0/`, `tokenizer.model`, GPU cluster, prompts as `Request` objects (prompt str, temperature float, nucleus_p float, rng_seed int, max_len int).  
Outputs: Generated text strings.  
Entry points: `run.py` for test run, or `InferenceRunner().run()` generator for streaming requests.  
Relevant files: `run.py`, `runners.py`, `model.py`, `checkpoint.py`, `tokenizer.model`.

The workflow orchestrates model loading, compilation of sharded compute functions, prompt processing (prefill KV cache while sampling first token), and iterative single-token generation using cached attention keys/values, until max length or EOS.

## Components

### run.py
- Defines helper function `create_grok_1_model() -> LanguageModelConfig` setting `LanguageModelConfig` and `TransformerConfig` with Grok-1 hyperparameters (e.g., vocab_size=128 * 1024, pad_token=0, eos_token=2, sequence_len=8192, emb_size=6144, num_layers=64, num_q_heads=48, num_kv_heads=8, num_experts=8, num_selected_experts=2, widening_factor=8, key_size=128, data_axis="data", model_axis="model", shard_activations=True).
- Defines `create_inference_runner(model: LanguageModelConfig, checkpoint_path: str, tokenizer_path: str) -> InferenceRunner` to instantiate `InferenceRunner` with `ModelRunner`(model=model, bs_per_device=0.125, checkpoint_path=checkpoint_path), name="local", load=checkpoint_path, tokenizer_path=tokenizer_path, local_mesh_config=(1, 8), between_hosts_config=(1, 1).
- Defines `generate_text(inference_runner: InferenceRunner, prompt: str, max_len: int = 100, temperature: float = 0.01) -> str` which calls `gen = inference_runner.run()` internally and uses `sample_from_model(gen, prompt, max_len=max_len, temperature=temperature)`.
- In `main()`, calls helpers to create model and runner, calls `inference_runner.initialize()`, generates text via `generate_text(inference_runner, prompt)` for example "The answer to life the universe and everything is of course", and prints the output.

### runners.py
- **ModelRunner**: Configures model dtype (bfloat16), computes batch sizes from bs_per_device * devices * replicas, creates hybrid JAX mesh, defines/transforms Haiku forward functions for full pass and logits-only, applies partition rules for sharding, loads or inits params via checkpoint restore. Supports quantization and activation sharding.
- **InferenceRunner**: Loads tokenizer, computes param sharding from shapes, compiles PJIT functions:
  - `new_memory`: Initialize KV cache for batch/seq_len.
  - `prefill_memory`: For a request slot, encode prompt, pad, process full prompt forward (with new memory, length tracking), sample first gen token, update global batch memory/settings/rngs/last_output.
  - `sample_step`: For all active slots, forward on last token using shared memory, sample next token, update memory (donate for efficiency).
- `run()` generator: Precompiles with dummy prompts for pad buckets, manages fixed batch slots (some free), yields for requests, fills slots via prefill, loops stepping all active, appends tokens per slot on host, yields decoded text when done, deactivates slot. Handles concurrency via free_slots list.

### model.py
- Architecture: Embeddings → 64 Transformer layers (RMSNorm → GQA MultiHeadAttention with RoPE & KV cache → residual → RMSNorm → MoELayer → residual) → output linear to logits.
- **MultiHeadAttention**: GQA (48 query / 8 KV heads, head_dim=128), supports caching via `Memory` (list of `KVMemory` per layer with k,v,step).
- **MoELayer**: Router selects top-2 of 8 experts per token, each expert is SwiGLU FFN; uses shard_map/vmap for dispatch (validation-focused, not optimized).
- Other: `RotaryEmbedding`, custom `Linear` with quantization, `apply_rules` for sharding specs (P('data'), P('model'), etc.).
- Forward callable via `make(mesh)` integrates sharding, returns `LanguageModelOutput` (logits, model_state=Memory).

### checkpoint.py
- `restore(checkpoint_path: str, state_shapes: Any, mesh, between_hosts_config, params_only: bool = False, state_sharding, init_state: Optional[Any] = None) -> Any` [comprehensive docstring added in PR #313]: Joins path to "ckpt-0", logs loading, uses `load_tensors` for parallel (ThreadPoolExecutor max_workers=32) unpickling of sharded files (tensor{i:05d}_{idx:03d}, filtered by process/tensor_indices), maps keys with `path_tuple_to_string` and rules via `get_load_path_str`/`replace_with_load_state` (tree flatten/map/replace with init fallback for missing), syncs via multihost_utils.broadcast, creates sharded global arrays. Handles `QuantizedWeight8bit`, supports params_only, rename/exclude rules.
- Utility functions [docstrings added]: `copy_to_shm`/`copy_from_shm` context managers for /dev/shm file ops; `fast_unpickle`/`fast_pickle` for accelerated I/O; sectioned code for clarity (e.g., Tensor loading, Checkpoint restoration).

### tokenizer.model & Others
- SentencePiece for subword tokenization (pad_token=0, eos_token=2).
- Dependencies: JAX (distributed arrays, pjit, shard_map), Haiku (modules/transform), NumPy/Jax.numpy, sentencepiece.
- checkpoints/: Directory for downloaded weights (torrent or HF).

## Initialization Sequence

```mermaid
sequenceDiagram
    participant User
    participant RunPy as run.py
    participant IR as InferenceRunner
    participant MR as ModelRunner
    participant Model as model.py
    participant Checkpoint as checkpoint.py
    participant JAX as JAX Runtime
    User->>RunPy: Execute main()
    RunPy->>RunPy: grok_1_model = create_grok_1_model()
    RunPy->>IR: inference_runner = create_inference_runner(model, CKPT_PATH, "./tokenizer.model")
    IR->>MR: initialize()
    MR->>Model: model config, init modules (bfloat16 dtype)
    Note over MR,JAX: Compute batch sizes, create mesh (data/model axes), sharding rules
    MR->>MR: hk.transform forward/logits_fn, pjit with specs
    MR->>Checkpoint: load_or_init() calls restore(shapes, mesh, sharding) [enhanced documentation]
    Note over Checkpoint: Parallel load_tensors, shm utils, state replacement rules
    Checkpoint->>MR: Sharded params (TrainingState)
    IR->>IR: Load tokenizer, compute param sharding, compile PJIT funcs (new_memory, prefill_memory, sample_step)
    IR->>IR: Precompile with dummy prompts for pad_sizes=(1024,)
    RunPy->>IR: gen = runner.run() called within generate_text() for demo
```

## Inference and Sampling Sequence

```mermaid
sequenceDiagram
    participant Gen as Generator (run())
    participant Req as Request
    participant Tok as Tokenizer
    participant Prefill as prefill_memory
    participant Step as sample_step
    participant LM as LM forward
    participant Samp as sample_token
    participant Mem as KV Memory
    participant Out as Output

    Note over Gen: Initial setup: memory, rngs, settings, last_output

    Gen->>Req: yield (wait for input)
    Req->>Gen: send Request(prompt, temp, p, seed, max_len)
    Gen->>Tok: encode(prompt) -> tokens
    Gen->>Gen: pad tokens, create settings, active=1
    Gen->>Prefill: call prefill_memory(tokens, len, new_settings, slot)
    Prefill->>LM: hk_forward(tokens, new_mem, length, active)  // process prompt
    LM->>Samp: sample_token from logits  // sample first token?
    Prefill->>Mem: update KV cache with prompt tokens + first?
    Prefill->>Gen: updated rngs, last_output, memory, settings
    loop Autoregressive Sampling (while active and < max_len)
        Gen->>Step: sample_step(params, rngs, last_output, memory, settings)
        Step->>LM: hk_forward(last_token, memory)  // decode step
        LM->>Samp: sample_token(logits, settings)
        Step->>Mem: update memory with new KV (donate old)
        Step->>Gen: new rngs, sample_output, memory
        Gen->>Gen: append token to sequence, copy to host
        alt Reached max_len or EOS?
            Gen->>Out: decode all tokens -> yield text
            Gen->>Gen: deactivate slot, free for new req
        end
    end
```

## Sharding and Distributed Execution

- **Mesh Configuration**: `make_mesh(local=(data_replicas, model_par), between_hosts=(data_hosts, model_hosts))` creates hybrid mesh for SPMD parallelism. E.g., local 1x8 shards model across 8 GPUs.
- **Sharding Specs**: Model params sharded per rules (e.g., embedding over model, attention QKV over data/model/head). Activations optionally sharded. KV Memory sharded over data axis.
- **PJIT & Compilation**: Functions wrapped in `hk.transform` then `pjit` with explicit in/out shardings, static args, donation for memory efficiency. Precompilation with dummies reduces first-run latency.
- **Multi-Host**: Checkpoint loading syncs via `multihost_utils`, assumes launched with `jax process_count()` matching topology.
- **Memory Optimizations**: bfloat16 compute, 8-bit weight quantization (dequant on fly), KV cache management, activation checkpointing/sharding, padding truncation.

## Sampling Mechanism

- **sample_token**: Scales logits by 1/temp, applies mask (-inf to disallowed), nucleus filter (sort probs, threshold at cumsum >=1-p, mask others to -inf), categorical sample from softmax. Returns token, prob, top-k tokens/probs.
- **top_p_filter**: Sorts logits descending, soft max to probs, finds minimal set summing to p mass.
- **Batch Integration**: Settings (temp, p, mask, active) broadcasted/vmap'ed across batch. Active flag skips inactive computations by resetting cache steps.
- **RNG**: Per-slot PRNG keys split and updated each step.
- **Defaults**: nucleus_p=1.0 (full dist), temp=0.01 for low randomness in tests, top_k=8 for auxiliary.

## Other Design Aspects

- **KV Caching**: `Memory` dataclass with layers of `KVMemory(k: [batch,heads,seqlen,head_dim], v:..., step:scalar)`. Updated via dynamic_update and pad_to_max_len. Supports variable lengths per slot via length param in forward.
- **Batching Strategy**: Fixed global batch_size, slots filled on-demand. Pad buckets (e.g., 1024) group similar lengths? Code uses bisect for bucket but pads to bucket size in prefill.
- **Error/Edge Cases**: Assumes sufficient memory/GPUs; handles long contexts by left-truncation/padding. No built-in EOS handling (relies on max_len or app logic). Quantized weights require custom unpickling.
- **Performance Notes**: MoE router/experts use JAX vmap/shard_map (serial per-token, inefficient for prod). Focus on correctness/single-host validation.
- **Extensibility**: Modular Haiku design allows custom configs/modules. Generator interface suits serving multiple prompts concurrently.
- **Dependencies & Setup**: `requirements.txt` (jax[cuda12_pip], haiku, etc.). Download ckpt via torrent/HF, place in checkpoints/.

This document captures the high-level design, derived from code analysis.