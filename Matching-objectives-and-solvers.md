# Matching objectives and solvers

Matching is an objective plus an ordered solver schedule. The schedule may
alternate hard coordinate updates and relaxed optimization, but the public
result is always a hard, function-preserving `TransformState`. Relaxed plans
exist only inside Sinkhorn and in optional ambiguity diagnostics.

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

Set `record_ambiguity: true` to retain the objective gap between the best and
second-best assignment for each discrete group. This is deliberately opt-in
because computing an exact second assignment needs additional LAP solves.

### `sinkhorn`

Optimizes relaxed transform logits using temperature `tau`, `learning_rate`,
and `max_steps`, then always hardens the result. The projection, complete
objective/gradient, optimizer update, and convergence loop are compiled as one
device computation. Pure Sinkhorn schedules support batched targets with one
stable RNG key per posterior record, so results do not depend on batch order or
worker chunking.

Sinkhorn currently supports only groups whose declared transform family is
`permutation`. A doubly stochastic matrix cannot express signs, RoPE rotations,
or a general orthogonal map, so schedules selecting `signed_permutation`,
`rotation_pairs`, or `orthogonal` groups are rejected during graph preparation.
Use `groups`/`components` to restrict Sinkhorn to plain groups and use
LAP/Procrustes for the others.

Set `record_ambiguity: true` to retain per-group mean/max row entropy and
mean/min assignment margin from the final transport plan. Full loss histories
remain separately opt-in through `record_loss_history`.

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
      record_ambiguity: false
    - solver: lap
      max_sweeps: 5
      tolerance: 0.0
```

The reference sample is unchanged on the first pass. With
`barycenter_passes > 1`, each completed pass produces a full aligned population;
its mean becomes the next reference, and only the final pass commits
user-facing artifacts.
