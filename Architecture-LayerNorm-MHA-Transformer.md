# LayerNorm MHA Transformer

Source: `align/architectures/layernorm_mha_transformer.py`  
Recipe family: `layernorm_mha_transformer`

This recipe targets pre-LayerNorm transformers with Flax head-structured
attention kernels. It emits a global residual-stream group, FFN hidden groups,
and structured attention components for every block.

## Groups

- `stream`: one global permutation shared by embeddings, attention and FFN
  stream axes, LayerNorm parameters, residual paths, and output heads.
- `heads`: one inter-head group per attention block, shared by Q, K, V, and O.
- `qk{i}`: an intra-head group shared by query and key coordinates in head slot
  `i`.
- `vo{i}`: an intra-head group shared by value and output coordinates in head
  slot `i`.
- `ffn`: the elementwise feed-forward hidden units in each block.

LayerNorm's elementwise scale and bias commute with stream permutations, but do
not admit the general orthogonal stream transforms used by the RMSNorm recipe.

## Attention circuits

For head $i$, attention depends on $QK_i=W_i^Q(W_i^K)^\top$ and
$OV_i=W_i^VW_i^O$. Head assignment uses distances between these circuits.
After heads are assigned, per-slot QK and VO coordinate groups are updated in
reference head-slot coordinates. Signed permutations capture exact coordinate
sign flips as well as permutations.

Positive diagonal Q/K and V/O rescalings are canonicalized by balancing paired
energies. GELU FFN units retain exact permutation symmetry but no scale symmetry.

## Minimal configuration

```yaml
architecture:
  family: layernorm_mha_transformer
pipeline: [canonicalize, match]
```
