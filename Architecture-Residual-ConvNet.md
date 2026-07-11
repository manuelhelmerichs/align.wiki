# Residual ConvNet

Source: `align/architectures/residual_convnet.py`  
Recipe family: `residual_convnet`  
Default roots: `core` and `batch_stats`

This recipe extends conv-channel symmetry discovery with residual topology and
FRN or BatchNorm parameter bindings. Residual addition requires all producers
and consumers on the added stream to share one channel transform; typed
`ResidualChannelTie` constraints encode that equality.

## Required topology

A parameter tree does not reveal which branches are added. Supply either
`<experiment_root>/module_graph.json`, discovered automatically, or explicit
`architecture.residual_connections`/`architecture.residual_topology` recipe
options. Omitting topology can produce channel groups, but cannot guarantee
residual equivariance.

## Exact scale symmetry

For FRN/TLU and BatchNorm/ReLU blocks, the exact modeled scale is *after* the
normalizer: its affine parameters are divided and every consumer is multiplied.
The conv kernel before normalization is not rescaled, because finite
normalization epsilon breaks that apparent symmetry. Those pre-normalization
bindings have `scale_power: 0`: they still permute but do not scale.

## Canonical forms

Two `canonicalize.strategy` options exist:

- `balanced` (default): the minimum-norm orbit representative — per tied
  channel group, the joint energy of all scale-carrying producers (norm affine
  parameters, or bare conv kernel column plus bias) is equalized with the
  energy of all consumers. For fully norm-attached stacks both energies depend
  only on the group's own scale, so balancing is one-shot for any residual
  topology; bare-conv chains and residual cycles converge through the same
  convex fixed point. A bare conv that both consumes and produces one tied
  group (a single-conv residual branch) couples channels within the group;
  the fixed point handles it with damped steps plus an exact common-shift
  line minimization.
- `unit_norm`: joint producer energy folded to 1 per channel. One shot for
  post-normalization affine producers; bare-conv groups are folded in graph
  order, and bare-conv residual scale cycles are rejected (no one-shot
  canonical scale exists — use `balanced`).

On the real `resnet7_tiny` FRN chains (canonicalization only, 3 chains x 20
samples), `balanced` dominates `unit_norm` on every chain metric and, unlike
`unit_norm`, does not raise max split R-hat above raw: raw 34.7 / `unit_norm`
39.5 / `balanced` 30.3, with mean pairwise distance 24.4 / 11.4 / 8.7 —
hence the default.

## Minimal configuration

```yaml
architecture:
  family: residual_convnet
  parameter_root: core
  batch_stats_root: batch_stats
pipeline: [canonicalize, match]
```
