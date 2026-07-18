# Configuration reference

Configuration is YAML loaded by `align.config`. Use the files in
`configs/examples` as executable starting points and `--validate-only` to check
paths, recipe discovery, graph construction, and solver compatibility without
processing samples.

## Top-level sections

### `paths`

Defines the experiment, sample, tree, output, and optional calibration/artifact
locations. Samples are leaf-order NPZ files plus a pickled PyTree definition.
Relative paths are
resolved according to the config loader's path rules and stored resolved in run
state.

### `selection`

Chooses posterior records by chain, per-chain count, step, total limit, and
reference chain/sample. The reference must survive selection.

### `architecture`

`family` selects a registered recipe. `parameter_root` and architecture-specific
`recipe_kwargs` control discovery. Residual models may additionally provide
topology/connection metadata. See the individual architecture pages for
supported structure.

### `pipeline`

An ordered list of `canonicalize`, `center_softmax_head`, and `match` stages.
The conventional order is:

```yaml
pipeline: [canonicalize, match]
```

### `canonicalize`

`strategy` chooses the canonical orbit representative for dense chains and
conv stacks: `balanced` (default, minimum-norm) or `unit_norm` (unit producer
energy); attention and RMSNorm circuit plans have a single fixed form and
reject the option. Other options are `epsilon`, `include_bias_in_norm`,
`activation`, and `degenerate_channels` (`preserve`, `zero_outgoing`, or
`canonical_vector`). Dense and convolutional scale plans require an explicit
`activation` because it cannot be inferred from weights; non-homogeneous
activations such as GELU are rejected. Attention and RMSNorm circuit plans do
not use `activation` and reject it as a meaningless option. Architecture-specific
graph constraints select the canonicalization plan without changing the
pipeline stage name.

Graph-derived dense/conv canonicalization plans are prepared once per executor
and reused for every sample.

### `center_softmax_head`

Opt-in post-processing for classification runs: translates the softmax head to
zero-mean class columns, which preserves predictive probabilities exactly but
changes logits (see [Theory and concepts](Theory-and-concepts)). `head` names
the head module as a dot path (e.g. `core.Dense_0`); leave it unset to
auto-detect the unique structural head (a bound 2-D kernel with an unbound
class axis). Trees with several candidate heads require the explicit path.

### `match`

Selects the objective, ordered `solvers`, `barycenter_passes`, and calibration
settings required by Fisher objectives. See [Matching objectives and
solvers](Matching-objectives-and-solvers).

### `runtime`

Controls seed, device/platform behavior, worker parallelism, per-device batch
size, progress/state flushing, resume validation, and intermediate output.
Runtime settings do not alter the mathematical configuration digest.
`mps_async_dispatch` may be set explicitly to `true` or `false`; leaving it
unset preserves the environment/plugin default.

All solver counts are positive integers; temperatures and learning rates are
finite and positive; tolerances and initialization scales are finite and
non-negative. `harden` is not a configuration option: every public matching
result is hard. Optional `record_ambiguity` and `record_loss_history` control
diagnostic detail.

Worker controls include `max_worker_retries` (transient failures only),
`worker_threads`, and `allow_device_sharing`. The last setting defaults to
false because multiple JAX processes on one CUDA/MPS device duplicate
compilation and contend for memory.

## CLI overrides

```bash
uv run align CONFIG --validate-only
uv run align CONFIG --dry-run
uv run align CONFIG --output-dir PATH
uv run align CONFIG --resume
uv run align CONFIG --list-samples
uv run align CONFIG --force-cpu
uv run align CONFIG --force-gpu --per-device-batch 128
```

Use the CLI help and the config dataclasses in `align/config` as the exact
reference for less common fields; this page describes the stable conceptual
schema rather than duplicating every default.

Pipeline CLI overrides prune inactive stage sections, and changing
`architecture.family` replaces the prior family mapping instead of retaining
incompatible options.
