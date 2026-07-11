# Configuration reference

Configuration is YAML loaded by `align.config`. Use the files in
`configs/examples` as executable starting points and `--validate-only` to check
paths, recipe discovery, graph construction, and solver compatibility without
processing samples.

## Top-level sections

### `paths`

Defines the experiment, sample, tree, output, and optional calibration/artifact
locations. `sample_format` is currently `pytree_npz`. Relative paths are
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

An ordered list containing `canonicalize`, `match`, or both. The conventional
order is:

```yaml
pipeline: [canonicalize, match]
```

### `canonicalize`

Dense-chain options include `strategy` (`balanced` or `unit_norm`),
`include_bias_in_norm`, numerical tolerances/iteration controls, and
`degenerate_channels` (`preserve`, `zero_outgoing`, or `canonical_vector`).
Architecture-specific graph constraints select other canonicalization plans
without changing the pipeline stage name.

### `match`

Selects the objective, ordered `solvers`, `barycenter_passes`, and calibration
settings required by Fisher objectives. See [Matching objectives and
solvers](Matching-objectives-and-solvers).

### `runtime`

Controls seed, device/platform behavior, worker parallelism, per-device batch
size, progress/state flushing, resume validation, and intermediate output.
Runtime settings do not alter the mathematical configuration digest.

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
