# Grok-1 Example Codebase Overview

## Goal
This repository provides JAX and Haiku example code for loading the open-weights Grok-1 model (314 billion parameters) and running inference on it. The primary purpose is to demonstrate how to initialize the model architecture, load the massive checkpoint weights, set up distributed computation via JAX sharding, and perform token generation (sampling) from prompts. It serves as a starting point for researchers and developers to experiment with or build upon the Grok-1 model, which is a large language model designed for advanced natural language tasks. The code focuses on inference validation rather than efficient production deployment or training.

Key capabilities:
- Load model weights from checkpoint (supports torrent or Hugging Face download).
- Tokenize input using SentencePiece.
- Run autoregressive generation with top-k and nucleus (top-p) sampling.
- Handle distributed execution across multiple GPUs using JAX's SPMD and pjit mechanisms.

The model requires significant computational resources (e.g., multiple high-end GPUs with ample memory) due to its size.

## Architecture
The codebase implements a decoder-only transformer architecture with Mixture-of-Experts (MoE) layers, optimized for large-scale inference in JAX. Core elements include:

- **Embedding Layer**: Projects input tokens to embedding dimension (6,144).
- **Transformer Layers** (64 layers):
  - **Multi-Head Attention (MHA)**: Grouped Query Attention (GQA) with 48 query heads and 8 key-value heads. Head dimension is 128. Uses Rotary Position Embeddings (RoPE) for positional encoding. Supports key-value caching for efficient autoregressive generation.
  - **MoE Feed-Forward Network (FFN)**: Replaces standard FFN with 8 experts; 2 experts activated per token via a router (top-k selection). Each expert uses SwiGLU activation (GeLU variant). Widening factor of 8 for intermediate dimensions.
  - **Normalization**: RMSNorm (instead of LayerNorm) before attention and MoE.
- **Output Layer**: Projects final hidden states to vocabulary size (131,072 tokens) for logit computation.
- **Additional Features**:
  - Maximum context length: 8,192 tokens.
  - Precision: bfloat16 for forward pass; supports 8-bit weight quantization.
  - Sharding: Model and data parallelism via JAX meshes (data and model axes).
  - Memory Management: KV cache for attention, activation sharding to reduce memory footprint.

The architecture is defined in `model.py` using Haiku modules. Inference is orchestrated through runners in `runners.py`, with checkpoint loading in `checkpoint.py`. Distributed setup uses JAX's `pjit` and `shard_map` for partitioning across devices.

High-level flow:
1. Tokenize prompt → Embed → Process through transformer layers (attention + MoE) → Logits → Sample next token → Repeat.

## System Context Diagram
```mermaid
C4Context
    title Grok-1 Inference System Context

    Person(user, "User/Developer") {
      * Runs inference script
    }

    System(grok_runner, "Grok-1 Runner") {
      This codebase: Loads model, checkpoint, tokenizer; runs distributed inference on GPUs.
    }

    System_Ext(checkpoint_provider, "Checkpoint Provider") {
      Hugging Face Hub or Torrent client
    }

    System_Ext(hardware, "GPU Hardware") {
      Multi-GPU cluster (e.g., via JAX devices)
    }

    System_Ext(tokenizer_file, "Tokenizer File") {
      SentencePiece model (tokenizer.model)
    }

    user --> grok_runner : Executes run.py (with added comments, try-except error handling, f-string logging)
    grok_runner --> checkpoint_provider : Downloads weights (ckpt-0/)
    grok_runner --> hardware : Distributed computation (sharded model/activations)
    grok_runner --> tokenizer_file : Loads tokenizer for input/output
    hardware --> grok_runner : Generated tokens/logits
    grok_runner --> user : Decoded text output
```

## Key Components
- **model.py**: Core model definition.
  - `TransformerConfig` and `LanguageModelConfig`: Hyperparameters and configuration.
  - `MultiHeadAttention`: Implements GQA with RoPE and KV caching.
  - `MoELayer` and `Router`: Handles expert selection and computation (inefficient for validation).
  - `RMSNorm`, `Linear` (custom with quantization support), `RotaryEmbedding`.
  - Partition rules for sharding (e.g., attention weights sharded over data/model axes).

- **checkpoint.py**: Checkpoint loading utilities.
  - Supports loading large, sharded checkpoints with multiprocessing and shared memory.
  - Handles `QuantizedWeight8bit` for memory-efficient loading.
  - Integrates with JAX for multi-host synchronization.

- **runners.py**: Orchestrates model execution and sampling.
  - `ModelRunner`: Sets up forward pass, sharding mesh, initializes params from checkpoint.
  - `InferenceRunner`: Manages inference loop, batching, padding, sampling (top-k=8, nucleus-p).
  - Sampling functions: `sample_token` with temperature and masking.

- **run.py**: Entry-point script enhanced with configuration comments, try-except error handling around model initialization and inference calls, f-string logging for errors, and improved output formatting.
  - Instantiates config matching Grok-1 specs.
  - Initializes runner with local/global mesh configs.
  - Runs test inference on a sample prompt and prints output.

- **Supporting Files**:
  - `tokenizer.model`: Binary SentencePiece tokenizer (131k vocab).
  - `requirements.txt`: Dependencies (JAX CUDA, Haiku, NumPy, SentencePiece).
  - `checkpoints/`: Directory for weights (must download `ckpt-0/`).
  - `pyproject.toml`: Linting config (Ruff).

## Container Diagram
```mermaid
C4Container
    title Grok-1 Runner Container Diagram

    System_Boundary(c1, "Grok-1 Runner") {
        Container(script, "Inference Script", "run.py", "CLI entry point: configs model with explanatory comments, initializes runner in try-except, runs test generation with error handling and f-string logging")
        ContainerDb(checkpoints, "Checkpoint Storage", "checkpoints/ckpt-0/", "Model weights (314B params, possibly quantized)")

        Container(model_impl, "Model Implementation", "model.py + Haiku modules", "Transformer with MoE, attention, embeddings; sharded params")
        Container(ckpt_loader, "Checkpoint Loader", "checkpoint.py", "Loads/distributes weights across hosts/devices")
        Container(runners, "Inference Runners", "runners.py", "ModelRunner (setup), InferenceRunner (sampling loop); JAX pjit/mesh")
        ContainerDb(tokenizer, "Tokenizer", "tokenizer.model + SentencePiece", "Encodes/decodes text to/from tokens")

        Container(jax_runtime, "JAX Runtime", "JAX lib", "Distributed execution: sharding, pmap/shard_map, bfloat16 compute")
    }

    Rel(script, runners, "Uses")
    Rel(runners, model_impl, "Initializes/transforms")
    Rel(runners, ckpt_loader, "Loads params via")
    Rel(model_impl, checkpoints, "Params from")
    Rel(runners, tokenizer, "Tokenizes prompt/response")
    Rel(runners, jax_runtime, "Executes on")
    Rel(jax_runtime, checkpoints, "Shards/distributes")
```

## Design Decisions
- **JAX + Haiku**: Chosen for automatic differentiation, just-in-time compilation, and seamless support for distributed arrays (sharding/meshes). Enables SPMD parallelism without custom kernels for core ops, though MoE is inefficient.
- **MoE Implementation**: Simplified router and expert computation using `shard_map` and vmap for validation/correctness over performance. Trade-off: Higher compute/memory vs. no need for fused kernels (as in prod systems).
- **Sharding Strategy**: Explicit partition rules (e.g., attention Q/K/V over data/model axes) to balance load and minimize communication. Supports activation sharding to fit large batches/contexts in memory.
- **Quantization**: 8-bit weights (`QuantizedWeight8bit`) to reduce memory footprint during loading/inference, with dequantization on-the-fly.
- **Inference Focus**: KV caching and autoregressive sampling optimized for generation; no training code. Defaults to low temperature for deterministic output in tests.
- **Resource Requirements**: Assumes GPU clusters (e.g., 8 GPUs local mesh); batch size scaled by devices. Trade-off: Accessibility (requires high-end hardware) vs. handling massive model.
- **License (Apache 2.0)**: Applies to code and weights, enabling open use/modification.
- **Tokenizer**: SentencePiece for BPE-like subword tokenization, separate from model for modularity.
- **Error Handling/Logging**: Basic logging for ranks/devices; focuses on core functionality over robustness.
- **Trade-offs**:
  - Memory vs. Speed: bfloat16 and quantization save memory but may impact precision.
  - Simplicity vs. Efficiency: No optimized MoE (e.g., expert parallelism) to prioritize correctness.
  - Distributed Loading: Multihost utils for syncing large files, but requires fast storage/network.