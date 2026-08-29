# Developer reference

## Package map

- `align/architectures`: recipe discovery and composable symmetry rules.
- `align/symmetry`: graph types, bindings, constraints, tensor actions, and
  component definitions.
- `align/canonicalization`: architecture-dispatched scale plans and
  `ScaleState`.
- `align/matching`: objectives, solver updates, schedules, attention-specific
  updates, Fisher estimators, and `TransformState`.
- `align/config`: typed YAML loading and validation.
- `align/runtime`: stage execution, batching, workers, artifacts, resume state,
  and diagnostics.
- `align/samples.py` and `align/sample_manifest.py`: the canonical
  `WeightSample`, the NPZ codec, and the selected sample inventory.

- `align/benchmarks`: the alignment benchmark suite -- exact synthetic orbits,
  posterior-level metrics and cases, the regression harness, and the
  `python -m align.benchmarks` CLI. It also carries frozen external-data study
  records under `align/benchmarks/data/`; these are research evidence, not CI
  thresholds. It may import `align`; `align` must never import it.

`align` depends on nothing outside itself. It has no sampler, experiment, or
campaign-registry import, and no repository-root path assumption: nothing walks
from `__file__` to a `runs/`, `results/`, or `cache/` tree. Everything a run
needs arrives through `PathConfig` or a call argument. That is what lets
consuming projects vendor `align` as a submodule and keep their own layout.

The one thing `align` cannot do alone is rebuild the model and data behind a
saved run, which only the sampler that wrote it knows. Function-space
benchmark metrics therefore come in through
`python -m align.benchmarks posterior --evaluator module:function`, a factory
supplied by the consuming project.

The [alignment-instrument study](Alignment-instrument-study) follows this
boundary. Its MILE/SMILE samples are not copied into or loaded from another
repository. The committed protocol identifies them by stable content
fingerprints, and the committed summary freezes all 128 measured cell outputs.

## Architecture extension model

An `ArchitectureRecipe` discovers modules and composes rules into one
`SymmetryGraph`. Rules in `align/architectures/rules.py` add groups, tensor-axis
bindings, constraints, and a `ComponentSpec` through `SymmetryGraphBuilder`.
Recipes are registered with `@register_recipe` and selected by
`architecture.family` from a static built-in module map.

Every `AxisBinding` identifies a logical tensor axis and group. Its `role` is
`out` for producers or `in` for consumers; matching ignores the role, while
scale application divides producers and multiplies consumers. `scale_power: 0`
keeps a binding in permutation matching but excludes it from scale action.
Selectors restrict a binding to fixed coordinates on other axes, and
`transform_scope` can restrict which transform families apply.

Typed constraints express relationships that cannot safely be inferred from
axis incidence alone: MHA circuits, GQA/RoPE circuits, RMSNorm scaling, and
residual channel ties. Components must partition graph groups and serve as
stable units for selection and cross-network matching.

## Canonicalization dispatch

`ScaleCanonicalizer` selects a plan from typed constraints and component kinds:

- `dense_chain`
- `conv_producer_energy`
- `attention_balance`
- `rmsnorm_gqa_rope`

Plans compute positive vectors keyed by stable group or constraint IDs and
apply them through `SymmetryGraph.apply_scales`. Degenerate cleanup is an
explicit post-pass. New plans should be accompanied by orbit-collapse,
idempotence, equivariance, and function-invariance tests.

## Matching internals

`TransformState` stores typed hard transforms: permutation indices, signed
indices/signs, or continuous rotation/orthogonal matrices. Optional relaxed
logits/matrices are internal to Sinkhorn, while stable group order drives
hardening and explicitly represented artifacts. Objectives
implement full graph values and, where possible, group-linearized costs.
`SolverSequence` applies configured steps; `match_sample` and `match_batch` are
the order-free graph-level APIs. `match_temporal_sequence` is the separate
fixed-reference, transition-regularized API for ordered plain-permutation
paths. Structured attention head matching lives separately in
`align/matching/attention.py` because head assignment changes the coordinate
frame for per-slot groups.

`SymmetryGraph.__post_init__` builds immutable adjacency indexes (bindings by
tensor/group, sorted application bindings, tensors by group, component owner,
and repeated-term metadata). LAP execution keeps a sweep-local transformed
tensor cache and invalidates only tensors adjacent to a changed group. Flattened
conv channels use one repeated/strided binding instead of one binding object per
spatial position.

Canonicalization is explicitly NumPy/CPU work and uses persistent path-copy
tree edits; untouched arrays are shared. Matching graph actions use the same
path-copy helper, while compact permutations apply through gather rather than
dense matrix multiplication.

## Tests and benchmarks

`uv run pytest` collects `tests/`, organized by the code domain it exercises
rather than by a theory/implementation distinction:

- `tests/architectures`, `tests/canonicalization`, `tests/matching`, and
  `tests/symmetry` cover mathematical contracts, graph construction, exact
  orbits, objectives, solvers, and function invariance.
- `tests/config`, `tests/runtime`, and `tests/samples` cover configuration,
  sample IO, stages, resume, parallelism, and artifact layouts.
- `tests/benchmarks` covers the benchmark cases, metrics, harness, and CLI.
- top-level test modules cover cross-cutting entry points such as the CLI and
  device selection.

No module may mutate global JAX state such as `jax_enable_x64` at import time —
that leaks into every later test in the session.

Test modules must not import helpers from other test modules. Shared test-only
support belongs in an explicitly named private helper module. Reusable research
models and exact-orbit builders belong to `align/benchmarks` and expose public
names when tests use them.

Run the benchmark harness from the repository root:

```bash
uv run python -m align.benchmarks --help
uv run python -m align.benchmarks regression --fast
```

Run the standard checks:

```bash
uv sync --extra dev
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

Pytest forces CPU by default. On Apple Silicon, exercise the same suite through
the experimental JAX MPS plugin with:

```bash
uv sync --extra dev --extra mps
uv run pytest --jax-platform=mps
```

Set `ALIGN_TEST_PLATFORM=mps` for the equivalent persistent shell or automation
configuration. `--jax-platform=auto` leaves JAX platform discovery untouched.

When behavior or configuration changes, update the relevant wiki page, example
configuration, and tests in the same change. Because `wiki/` is a submodule,
commit and push the wiki change first, then commit the updated submodule pointer
in the main repository.

`align` is designed to be consumed as a submodule by the research projects that
supply the samplers, campaigns, and experiments using it. A breaking change here
is a two-repository change: land it, then move the consuming project's submodule
pointer and fix its callers in the same session.
