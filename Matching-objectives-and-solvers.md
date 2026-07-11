# Matching objectives and solvers

Matching is an objective plus an ordered solver schedule. The schedule may
alternate hard coordinate updates and relaxed optimization before hardening the
final `TransformState`.

## Objectives

### `euclidean`

The default objective sums squared differences between all reference tensors
and the transformed target tensors. The graph provides exact per-group LAP
linearizations even when a group binds several tensors or disjoint slices.

### `diagonal_fisher`

This objective weights coordinate residuals by a diagonal empirical
Fisher/Gauss-Newton metric evaluated at the reference. Calibration inputs and a
model apply function are required to estimate the weights. The metric remains
coordinate-separable, so LAP updates are available.

### `relative_fisher`

This objective uses matrix-valued activation second moments on declared input
axes rather than a coordinatewise diagonal. It captures correlations discarded
by diagonal Fisher weights. Its group dependence is not generally LAP-linear,
so it is Sinkhorn-only.

## Solver steps

### `lap`

Alternating linear assignment updates. Dispatch follows each group's transform
family: ordinary LAP for permutations, signed LAP for signed permutations, and
closed-form paired projections for `rotation_pairs`. Sweeps stop at the
configured tolerance or `max_sweeps`.

### `sinkhorn`

Optimizes relaxed transform logits using temperature `tau`, `learning_rate`,
and `max_steps`, then hardens the result. Pure Sinkhorn schedules support
batched targets.

### `procrustes`

Uses an SVD-based orthogonal Procrustes update for `orthogonal` groups. It is
primarily used by the optional orthogonal residual-stream mode in the
RMSNorm/GQA/RoPE recipe.

## Example schedule

```yaml
match:
  objective:
    type: euclidean
  barycenter_passes: 2
  solvers:
    - solver: lap
      max_sweeps: 25
      tolerance: 0.0
    - solver: sinkhorn
      max_steps: 200
      tau: 0.1
      learning_rate: 0.01
    - solver: lap
      max_sweeps: 5
      tolerance: 0.0
```

The reference sample is unchanged on the first pass. With
`barycenter_passes > 1`, each completed pass produces a full aligned population;
its mean becomes the next reference, and only the final pass commits
user-facing artifacts.
