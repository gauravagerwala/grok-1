# Design: Workflow #2 - Model Loading and Initialization

## Overview

This workflow defines the Grok-1 model architecture using JAX and Haiku, and handles loading model parameters from a sharded checkpoint or initializing them randomly. It supports advanced features like 8-bit weight quantization, activation sharding for memory efficiency, and distributed sharding across multiple GPUs and hosts via JAX's SPMD parallelism.

**Inputs:**
- Model configurations (`LanguageModelConfig`, `TransformerConfig`) specifying Grok-1 hyperparameters (e.g., 64 layers, 6144 embed dim, MoE with 8 experts/2 selected, GQA with 48/8 heads).
- Checkpoint path (e.g., `./checkpoints/ckpt-0/` containing sharded tensor files).
- Mesh configurations: `local_mesh_config` (GPUs per host, e.g., (1, 8)), `between_hosts_config` (replicas/hosts).
- Dummy init data for shape inference and initialization.

**Outputs:**
- `TrainingState` with sharded parameters (`params`), ready for use in forward passes or inference/training loops.

The process ensures efficient loading of 314B parameters, correct mapping between checkpoint structure and model params (via rename/exclude rules), and proper distribution to devices.

**Entry Point:** `runners.ModelRunner.load_or_init()` or `checkpoint.restore()`.

## Components

### Model Definition (`model.py`)
- **Configurations:**
  - `TransformerConfig`: Core params including `emb_size=6144`, `key_size=128`, `num_layers=64`, `num_q_heads=48`, `num_kv_heads=8`, MoE settings (`num_experts=8`, `num_selected_experts=2`, `widening_factor=8`), sharding axes (`data_axis`, `model_axis`), activation sharding flag.
  - `LanguageModelConfig`: Extends with `vocab_size=131072`, `sequence_len=8192`, embedding/output scales, `make()` method to instantiate `LanguageModel` Haiku module (embeddings → transformer → output logits).
- **Architecture Modules:** Haiku-based decoder-only transformer with RMSNorm, Multi-Head Attention (GQA, RoPE, KV caching), MoE FFN (SwiGLU), custom Linear with quantization support.
- **Sharding:** `partition_rules()` returns specs like `P('model', None)` for weights, enabling data/model parallelism.
- **Initialization:** Uses Haiku initializers with config scales; supports `fprop_dtype=jnp.bfloat16`.

### Orchestration (`runners.py`)
- **`ModelRunner` dataclass:** Central coordinator.
  - `initialize(init_data, local_mesh_config, between_hosts_config)`: Computes batch sizes, creates JAX mesh, defines `forward` and `logits_fn` via `hk.transform` and `pjit` for sharded execution, derives `state_sharding` using `eval_shape` and partition rules.
  - `load_or_init(init_data, from_checkpoint=True)`: Branches to checkpoint loading or random init; wraps in mesh context for sharding.
- Supports custom `init_fn`, RNG seeding, transform flags for full state (params/optimizers in future).

### Checkpoint Handling (`checkpoint.py`)
- **`restore(checkpoint_path, state_shapes, mesh, between_hosts_config, state_sharding, params_only, init_state)`:** Loads and shards params.
  - `load_tensors()`: Multithreaded (32 workers) parallel unpickling of sharded files (`tensor{i:05d}_{idx:03d}`) based on process index.
  - `replace_with_load_state()`: Maps checkpoint keys to model structure using regex rename/exclude rules, fills missing with zeros or init.
  - Assembly: Flattens/unflattens trees. (Sanity param key checks removed in recent PR update)
  - Distribution: `multihost_utils.host_local_array_to_global_array` to create sharded global arrays.
  - **New Monitoring and ML Features:** Added SQLite database (`create_database`, `record_data`) for logging latency (per ping intensity) and packet loss data. Includes scikit-learn LinearRegression (`train_model`) to predict packet loss from latency for decomposing input/output charges in data processing. `analyze_task_startup` assesses info losses at task start via oscillation modeling and predictions. `join_data_with_external_source` provides a bridge for joint data processing with external sources, enabling ML on administrative values and cross-code integration as per PR intent.
- **Optimizations:** `fast_unpickle`/`fast_pickle` using `/dev/shm` temp files for I/O speed; handles `QuantizedWeight8bit`.
- Logging per rank for debugging.

## Sequence Diagram

```mermaid
sequenceDiagram
    participant S as Script/User
    participant MR as ModelRunner
    participant MD as Model (model.py)
    participant CL as Checkpoint (checkpoint.py)
    participant JM as JAX Mesh
    participant D as Devices

    S->>+MR: new ModelRunner(config)
    MR->>+MD: model.make(mesh) [in init]
    Note right of MR: initialize(local_mesh_config, between_hosts_config, init_data)
    MR->>+JM: make_mesh(configs)
    JM-->>-MR: mesh
    MR->>+MR: hk.transform(forward) & pjit
    MR->>+MR: compute state_sharding via eval_shape & partition_rules

    alt Load from Checkpoint
        MR->>+MR: load_or_init(init_data, from_checkpoint=True)
        MR->>+MR: eval_shape(init_fn) -> shapes
        MR->>+CL: restore(path, shapes, mesh, sharding, params_only=True)
        Note right of CL: load_tensors(): parallel unpickle sharded tensors<br/>from ckpt-0/tensorXXXX_YYY
        Note right of CL: Assembly: tree operations and sharding WITHOUT param key sanity check (removed in PR #336 for potentially faster loading but reduced validation)
        Note right of CL: New features added: DB logging for latency/packet loss, ML model for prediction/analysis, data joining bridge
        CL->>+JM: host_local_to_global_array(state, mesh, sharding)
        JM->>+D: Shard params across devices/hosts
        D-->>-JM: 
        JM-->>-CL: Sharded state
        CL-->>-MR: params
    else Random Init
        MR->>+MR: load_or_init(init_data, from_checkpoint=False)
        MR->>+MR: init_fn(rng, init_data) -> forward.init(rng, inputs)
        Note right of MR: Generates random params matching shapes
        MR->>+JM: Shard new params
        JM-->>-MR: Sharded params
    end

    MR-->>-S: Sharded TrainingState(params)
```

## Additional Design Aspects

### Sharding Strategy
- **Mesh Axes:** Data (batch parallelism/replicas), Model (parameter sharding).
- **Rules:** Explicit `PartitionSpec` for components (e.g., QKV projections sharded over heads/model axis, MoE experts replicated or sharded).
- **Activation Sharding:** Configurable to shard intermediates along data axis, reducing per-device memory.
- **KV Memory:** Sharded for caching in autoregressive generation.

### Quantization and Precision
- **8-bit Weights:** Checkpoint may contain `QuantizedWeight8bit`; dequantized on-the-fly in Linear layers.
- **Compute:** bfloat16 for forward pass to balance precision/speed.
- **Memory Management:** Sharding + quantization enable loading on limited hardware (e.g., 8x H100s).

### Error Handling and Validation
- Param key mismatch no longer raises ValueError (sanity check removed in recent update); potential for silent failures if checkpoint structure mismatches model expectations.
- Exclusion/rename rules for flexibility (e.g., adapting external checkpoints).
- Per-rank logging for distributed debugging.
- Shape consistency via `eval_shape` before loading.

### Trade-offs
- **Performance vs. Simplicity:** Uses JAX standard ops; MoE inefficient (no fused kernels/expert parallelism) for validation focus.
- **Resource Intensive:** Requires fast storage/network for multi-host loading; assumes high-end GPUs.
- **Extensibility:** Modular configs allow variants; easy integration with custom init_fns.

### Relevant Files
- `model.py`: Architecture, configs, partition rules.
- `runners.py`: ModelRunner, mesh setup, load_or_init.
- `checkpoint.py`: restore, tensor loading, sharding utils.
- `run.py`: Example config instantiation and runner usage.

This design prioritizes correctness and distributed scalability for the massive Grok-1 model.