# MLP

Source: `align/architectures/mlp.py`  
Recipe family: `mlp`  
Default parameter root: `params.fcn`

`MLPRecipe` discovers an ordered Flax-style dense chain and emits one hidden
symmetry group `mlp/h{j}` per non-output layer. Kernels use `(in_dim, out_dim)`
storage; kernel columns and biases produce a hidden group, while rows of the
next kernel consume it. The input and output coordinates are fixed.

## Symmetries

Every hidden layer supports a permutation of its units when its activation is
elementwise. Positively homogeneous activations (`relu`, `leaky_relu`, and
`tlu`) also support positive per-unit rescaling. `gelu` has the permutation
symmetry but not the dense scale symmetry and is rejected by the dense
canonicalization plan.

## Canonicalization

`balanced` iteratively equalizes the incoming energy of each unit with its
outgoing energy. `unit_norm` folds incoming norms forward through the chain.
Hidden biases may contribute to the selected norm via `include_bias_in_norm`,
but are always rescaled with their unit so the affine function is preserved.

## Matching

Each hidden group is an ordinary permutation group. LAP gives exact
coordinate-wise assignment updates for the Euclidean and diagonal-Fisher
objectives; Sinkhorn provides a relaxed alternative and is required for the
relative-Fisher objective.

## Minimal configuration

```yaml
architecture:
  family: mlp
  parameter_root: params.fcn
pipeline: [canonicalize, match]
```
