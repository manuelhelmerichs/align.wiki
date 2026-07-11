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

Canonicalization uses joint energy over every producer of a tied channel group.
This handles branch merging in one shot for post-normalization affine producers.
Bare-conv groups are folded in graph order; unsupported bare-conv residual scale
cycles are rejected.

## Minimal configuration

```yaml
architecture:
  family: residual_convnet
  parameter_root: core
  batch_stats_root: batch_stats
pipeline: [canonicalize, match]
```
