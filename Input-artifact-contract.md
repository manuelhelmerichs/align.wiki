# Input artifact contract

`align` consumes sampler output through a sample codec and does not import the
producer package. The supported `pytree_npz` format matches MILE/SMILE-style JAX
PyTree artifacts, including those produced by the SMILE/MILE sampler bundled
with
[`bnn-posterior-samples`](https://github.com/manuelhelmerichs/bnn-posterior-samples).
Any producer that writes this layout works; nothing below assumes a particular
sampler.

## Required layout

```text
<experiment_root>/
  samples/
    <chain_id>/
      sample_<sample_id>.npz
  tree_sampling
```

`tree` is accepted when `tree_sampling` is absent. Directory and file stems only
need to end in an integer, so `chain_0/sample_12.npz` is also valid.

## Encoding

For every sample:

1. Flatten the parameter PyTree with `jax.tree.flatten(position)`.
2. Save leaves to NPZ in exactly that order.
3. Pickle the corresponding `PyTreeDef` once as the shared tree file.

`PyTreeNpzCodec` reads arrays in `np.load(path).files` order, checks the leaf
count, and calls `jax.tree_util.tree_unflatten`. NPZ keys are useful for humans,
but reconstruction depends on leaf order. The codec returns a canonical
`WeightSample`; recipes and solvers never read producer files directly.

## MILE and SMILE

Tabular FCNs generally use:

```yaml
architecture:
  family: mlp
  parameter_root: params.fcn
```

SMILE ResNet-style models generally use:

```yaml
architecture:
  family: residual_convnet
  parameter_root: core
  batch_stats_root: batch_stats
```

Residual connections must also be described by
`<experiment_root>/module_graph.json` or explicit recipe topology. Parameter
trees alone do not encode branch additions. The artifact carries typed
`input`, `conv`, `add`, and `dense` nodes plus directed `{source, target}`
edges; see
[Residual ConvNet](Architecture-Residual-ConvNet).
