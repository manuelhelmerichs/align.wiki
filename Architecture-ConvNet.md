# ConvNet

Source: `align/architectures/convnet.py`  
Recipe family: `convnet`  
Default parameter root: `core`

`ConvNetRecipe` models a plain convolutional feature extractor followed by a
dense classifier. Conv kernels are expected in Flax layout
`(kernel_height, kernel_width, in_channels, out_channels)`.

## Symmetries

Each internal channel set is a symmetry group. A group binds the output-channel
axis of its producer, any associated bias or channelwise parameters, and the
input-channel axis of its consumers. Parameter-free channel-preserving
operations are transparent.

At a conv-to-dense flatten boundary, features use channel-fastest order. If the
last feature map has $C$ channels, channel permutation is repeated over every
contiguous block `[pC, (p+1)C)` of the first dense kernel's input rows. These are
disjoint linear terms, so LAP linearization remains exact.

## Canonicalization and matching

Bare positively homogeneous conv channels and the dense classifier's hidden
units carry the ordinary producer/consumer scale symmetry, handled uniformly by
the conv-stack plan over the whole graph: `balanced` (default) equalizes each
channel's producer and consumer energies through the convex minimum-norm fixed
point; `unit_norm` folds each producer's energy to 1 in graph order. Channel
and hidden-unit permutations are matched through the graph in the same
schedule.

## Minimal configuration

```yaml
architecture:
  family: convnet
  parameter_root: core
pipeline: [canonicalize, match]
```
