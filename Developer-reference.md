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
- `align/benchmarks`: exact synthetic orbits and posterior-level regression
  harnesses.
- `align/samples.py`, `align/sample_formats.py`, and
  `align/sample_manifest.py`: the canonical `WeightSample`, codecs, and selected
  sample inventory.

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

`TransformState` stores group matrices or index vectors, optional relaxed
logits, stable group order, and hardening/artifact conversion. Objectives
implement full graph values and, where possible, group-linearized costs.
`SolverSequence` applies configured steps; `match_sample` and `match_batch` are
the graph-level APIs. Structured attention head matching lives separately in
`align/matching/attention.py` because head assignment changes the coordinate
frame for per-slot groups.

## Tests and benchmarks

`tests/theory` covers group actions, exact synthetic orbits, canonical forms,
objective updates, recipe construction, and function invariance.
`tests/implementation` covers configuration, sample IO, runtime stages, resume,
parallelism, CLI behavior, and artifact layouts.

Run the standard checks:

```bash
uv sync --extra dev
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

When behavior or configuration changes, update the relevant wiki page, example
configuration, and tests in the same change. Because `wiki/` is a submodule,
commit and push the wiki change first, then commit the updated submodule pointer
in the main repository.
