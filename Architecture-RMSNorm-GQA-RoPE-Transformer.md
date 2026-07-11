# RMSNorm, GQA, and RoPE Transformer

Source: `align/architectures/rmsnorm_gqa_rope_transformer.py`  
Recipe family: `rmsnorm_gqa_rope_transformer`

The sampler implements the corresponding causal decoder as
`sampling.architectures.RMSNormGQARoPETransformer`. It uses bias-free,
group-structured projections, half-split RoPE pairs, GELU feed-forward blocks,
and emits a parameter tree that this recipe consumes directly.

This recipe targets pre-norm decoder stacks with RMSNorm, rotary position
embeddings (RoPE), and grouped-query attention (GQA). Its symmetry model differs
from the LayerNorm/MHA family and is encoded by `RMSNormScaleConstraint` and
`GQARoPECircuitConstraint` records.

## Groups and transforms

- The residual stream uses `signed_permutation` by default. Setting
  `stream_transform_family: orthogonal` enables full orthogonal stream matching
  with Procrustes steps where the graph permits it.
- KV-head groups model the head sharing imposed by GQA.
- Per-query-head groups preserve the mapping from multiple query heads to a
  shared KV head.
- QK coordinates use `rotation_pairs`, respecting RoPE's paired two-dimensional
  structure rather than arbitrary coordinate permutations.
- VO coordinates use the compatible signed/permutation circuit action.

The recipe uses selector-restricted bindings to act inside a head slot without
mixing other slots. RMSNorm scale bindings may be marked `permute_only` when
they participate in the discrete stream action but not a general matrix action.

## Canonicalization

The architecture-specific plan folds RMSNorm gamma scales into adjacent linear
maps and balances the exact QK and VO circuit scale orbits. The resulting scale
state is applied through the common graph action.

## Minimal configuration

```yaml
architecture:
  family: rmsnorm_gqa_rope_transformer
  stream_transform_family: signed_permutation
pipeline: [canonicalize, match]
```

Use `orthogonal` only with a solver schedule containing compatible
`procrustes` updates.

## Sampling real networks

Select `RMSNormGQARoPETransformer` in a sampling experiment. The defining
dimensions are `d_model`, `num_kv_groups`, `heads_per_group`, `head_dim`, and
`ffn_dim`; `head_dim` must be even. The number of query heads is
`num_kv_groups * heads_per_group`. For example:

```yaml
model:
  model: RMSNormGQARoPETransformer
  vocab_size: 65
  context_len: 256
  d_model: 384
  n_blocks: 6
  num_kv_groups: 2
  heads_per_group: 3
  head_dim: 64
  ffn_dim: 1536
```

Sampler checkpoints wrap this model tree below `params`, so use
`parameter_root: params` when aligning those samples.
