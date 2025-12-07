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
- Defines `CKPT_PATH = "./checkpoints/"` as the path to the checkpoint directory.
- Defines Grok-1 hyperparameters via `LanguageModelConfig` and `TransformerConfig` with inline comments for clarity (e.g., `vocab_size=128 * 1024,  # 128K vocabulary size`, `pad_token=0`, `eos_token=2`, `sequence_len=8192,  # Sequence length`, `emb_size=48 * 128,  # Embedding size`, `num_q_heads=48,  # Query heads`, `num_kv_heads=8,  # Key/Value heads`, `num_layers=64,  # Number of layers`, `num_experts=8,  # Mixture of Experts (MoE)`, `num_selected_experts=2,  # Selected experts for MoE`, `shard_activations=True`, etc.).
- Instantiates `InferenceRunner` with parameters including `pad_sizes=(1024,)`, `runner=ModelRunner(model=grok_1_model, bs_per_device=0.125,  # Batch size per device, checkpoint_path=CKPT_PATH)`, `name="local"`, `load=CKPT_PATH`, `tokenizer_path="./tokenizer.model"`, `local_mesh_config=(1, 8),  # Configuration for the local execution mesh`, `between_hosts_config=(1, 1),  # Configuration for between-host execution`, all within a try-except block to handle initialization failures; logs error using f-string `f"Failed to initialize the inference runner: {e}"` and returns on exception.
- Calls `inference_runner.initialize()` within the try block.
- In a second try-except block, obtains generator via `gen = inference_runner.run()`, performs sampling with `sample_from_model(gen, inp, max_len=100, temperature=0.01)` where `inp = "The answer to life the universe and everything is of course"`, prints result using f-string `f"Output for prompt: '{inp}':\n{output}"`; logs inference errors similarly with f-string for consistency.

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
- `restore()`: Computes shapes, loads pickled sharded checkpoint files (handles `QuantizedWeight8bit`), copies to shared memory (/dev/shm) for fast access, syncs across hosts via broadcast, shards into JAX arrays matching specified sharding/mesh. Supports params_only, init_state fallback, rename/exclude rules.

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
    participant Logging
    User->>RunPy: Execute main()
    alt Try Initialize (with comments on config/meshes)
        RunPy->>IR: Create with config (comments added), MR, paths, meshes (comments added)
        IR->>MR: initialize(dummy_data, meshes)
        MR->>Model: model.initialize(), fprop_dtype=bf16
        Note over MR,JAX: Calculate batch sizes, create mesh (data, model axes)
        MR->>MR: hk.transform forward/logits_fn with pjit sharding
        MR->>Checkpoint: load_or_init -> restore(shapes, mesh, sharding)
        Checkpoint->>MR: Sharded params (TrainingState)
        IR->>IR: Load tokenizer, compile pjit funcs (sample_step, prefill_memory, new_memory) with shardings
        IR->>IR: Precompile with dummy prompts for pad_sizes
        else Exception
            RunPy->>Logging: logging.error(f"Failed to initialize the inference runner: {e}")
            RunPy->>User: return
        end
    alt Try Run and Sample
        RunPy->>IR: gen = run()  // generator setup with initial memory, settings, etc.
        Note over RunPy,IR: sample_from_model(gen, "The answer to life the universe and everything is of course", max_len=100, temperature=0.01)<br/>print(f"Output for prompt: '{inp}':\n{output}")
        else Exception
            RunPy->>Logging: logging.error(f"Failed during model inference: {e}")
        end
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

    Note over Gen: Called from run.py within try-except block for inference error handling and logging; Initial setup: memory, rngs, settings, last_output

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