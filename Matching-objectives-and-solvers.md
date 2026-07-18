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

On-the-fly Fisher/Gram calibration is intentionally a programmatic-only API:
it requires an apply function and calibration data that cannot be represented
faithfully in the run YAML. CLI runs consume explicit, checksummed
`weights_path`/`metrics_path` artifacts.

## Solver steps

### `lap`

Alternating linear assignment updates. Dispatch follows each group's transform
family: ordinary LAP for permutations, signed LAP for signed permutations, and
closed-form paired projections for `rotation_pairs`. Sweeps stop at the
configured tolerance or `max_sweeps`.

Set `record_ambiguity: true` to retain the objective gap between the best and
second-best assignment for each discrete group. This is deliberately opt-in
because computing an exact second assignment needs additional LAP solves.

## Temporal-gauge protocol

`match_temporal_sequence` is an opt-in protocol for ordered posterior draws;
it is intentionally separate from ordinary `match_sample`/`match_batch`
population alignment. Every draw is matched to one fixed population reference
while adjacent permutations pay unit-level Hamming distance:

$$
\sum_t C(\theta_t, P_t) + \lambda d_H(P_t, P_{t-1}).
$$

Because an L2 LAP payoff contributes at twice the cost scale, retaining the
previous assignment adds `lambda / 2` to its LAP entry. The `greedy` strategy
uses only that preceding transform. The `lookahead` strategy solves each
group's coupled assignment path exactly inside a rolling finite window using a
mixed-integer assignment formulation, then alternates across graph groups.
This future evidence avoids greedy hysteresis at genuine unit crossings.

The initial exact implementation accepts only plain-permutation,
LAP-linearizable graphs. Signed permutations, rotations, orthogonal maps,
structured attention assignments, and repeated-group QAP terms are rejected
rather than assigned an unjustified transition metric. Scale canonicalization
also remains a separate per-sample stage: canonicalize each draw first, then
pass the ordered canonical trees to the temporal matcher.

The returned diagnostics contain the complete transform sequence, per-edge
unit Hamming distances, step/group switch rates, exact base and regularized
assignment margins, fixed-reference costs, path roughness, the strategy/window,
and the regularization strength. Absolute `lambda` is in the objective's cost
units and should be selected campaign-wide; it is not generally transferable
between differently scaled campaigns.

### `sinkhorn`

Optimizes relaxed transform logits using temperature `tau`, `learning_rate`,
and `max_steps`, then always hardens the result. The projection, complete
objective/gradient, optimizer update, and convergence loop are compiled as one
device computation. Pure Sinkhorn schedules support batched targets with one
stable RNG key per posterior record, so results do not depend on batch order or
worker chunking. Each record owns its optimizer state, stopping step, and
convergence flag; a converged record is frozen while harder batch members
continue. Diagnostics therefore report per-record `steps` and `converged`.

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
`barycenter_passes > 1`, reference-independent stages run once and their output
feeds all matching passes. Each pass accumulates its next mean online while it
writes results; only the final pass commits aligned samples and match artifacts
to the public layout.

Mixed schedules expose their host/device phases during preflight. LAP and
Procrustes operate on a packed host view, Sinkhorn on a packed device view, with
one population transfer at each phase transition. A pure LAP schedule evaluates
its final hard objective with compact NumPy gathers and does not initialize JAX
for that calculation.
