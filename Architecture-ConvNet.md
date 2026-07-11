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

Bare positively homogeneous conv channels use producer/consumer scale actions;
the dense tail uses the dense-chain plan. Channel and hidden-unit permutations
are matched through the graph in the same schedule.

## Minimal configuration

```yaml
architecture:
  family: convnet
  parameter_root: core
pipeline: [canonicalize, match]
```
