# RMSNorm, GQA, and RoPE Transformer

Source: `align/architectures/rmsnorm_gqa_rope_transformer.py`  
Recipe family: `rmsnorm_gqa_rope_transformer`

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
