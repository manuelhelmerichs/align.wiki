# Theory and concepts

## Why weight samples need alignment

Neural-network parameters are not unique coordinates for functions. Reordering
hidden units, rescaling positively homogeneous channels, or changing a basis in
a compatible circuit can leave the realized function unchanged. A posterior in
parameter space therefore contains symmetry-related modes even when its
function-space behavior is simple.

Let a symmetry group $G$ act on parameter space $\Omega$ without changing
$f_\theta$. The orbit

$$[\theta] = \{g\cdot\theta : g\in G\}$$

contains functionally equivalent networks. `align` maps posterior samples to
comparable representatives of these orbits before weight-space statistics or
downstream generative models are applied.

## Vocabulary

**Symmetry**
: A transformation of parameters that preserves the represented function in
  the architecture and parameterization under consideration.

**Symmetry group**
: One independently transformable feature set, such as the hidden units of an
  MLP layer, channels in a convolutional stream, attention heads, or paired RoPE
  coordinates.

**Orbit**
: All parameter values reachable from one sample using modeled symmetries.

**Canonicalization**
: A deterministic, reference-free map that chooses one representative from a
  continuous symmetry orbit. In `align`, this removes exact positive scale
  symmetries.

**Matching**
: A reference-dependent optimization that chooses discrete or matrix-valued
  transforms so a target sample is close to a reference under an objective.

**Alignment**
: The complete post-processing pipeline. The usual order is
  `canonicalize` then `match`: first remove scale degrees of freedom, then solve
  the remaining correspondence problem.

**Recipe**
: Architecture-specific discovery and graph construction. A recipe translates
  a parameter tree and optional topology metadata into a `SymmetryGraph`.

**Symmetry graph**
: The common representation consumed by canonicalization and matching. It
  records groups, logical tensors, bound axes, producer/consumer roles, typed
  constraints, and components.

**Component**
: A named selection unit containing one or more symmetry groups, such as an MLP
  chain or an attention block.

**Reference and barycenter**
: Matching begins from a selected posterior sample. With multiple barycenter
  passes, later passes use the mean of the previously aligned population as the
  new reference.

## Canonicalization

For a positively homogeneous activation $\phi(\alpha x)=\alpha\phi(x)$ with
$\alpha>0$, one hidden channel can be divided on its producing side and
multiplied on every consuming side without changing the network. `align`
represents these factors in `ScaleState` and applies them through the same graph
bindings used for matching.

Two dense-chain strategies are available:

- `balanced` (default) equalizes incoming and outgoing energy. It is the
  minimum-total-squared-norm representative of the positive diagonal orbit.
- `unit_norm` fixes each hidden unit's incoming norm. It is useful when that
  specific canonical slice is desired, but may distort posterior geometry more
  than balancing.

Convolutional normalization blocks and attention circuits require different
exact scale actions. Their architecture pages describe the relevant producer
energies and circuit balancing. Near-zero channels use the configured
`degenerate_channels` policy: `preserve`, `zero_outgoing`, or
`canonical_vector`.

## Matching

For an MLP kernel stored as `(in_dim, out_dim)`, hidden permutations act as

$$W_\ell' = P_{\ell-1}W_\ell P_\ell^\top,\qquad b_\ell'=P_\ell b_\ell.$$

The same principle extends to convolutional channels, residual ties, attention
heads and intra-head circuits. `TransformState` stores the current hard or
relaxed transforms. Matching alternates group updates according to an explicit
solver schedule; see [Matching objectives and solvers](Matching-objectives-and-solvers).

## Supported architecture and algorithm matrix

| Recipe (`architecture.family`) | Structural symmetries | Canonicalization | Matching transforms |
|---|---|---|---|
| [`mlp`](Architecture-MLP) | Hidden-unit channels | Dense `balanced` or `unit_norm` | Permutations |
| [`convnet`](Architecture-ConvNet) | Conv channels, flatten boundary, dense hidden units | Conv producer energy plus dense scaling | Permutations |
| [`residual_convnet`](Architecture-Residual-ConvNet) | Residually tied channels, conv/FRN/BN/dense axes | Joint producer energy for exact post-norm or bare-conv scales | Permutations |
| [`layernorm_mha_transformer`](Architecture-LayerNorm-MHA-Transformer) | Global stream, FFN units, heads, QK and VO coordinates | Attention circuit balancing | Permutations and signed permutations |
| [`rmsnorm_gqa_rope_transformer`](Architecture-RMSNorm-GQA-RoPE-Transformer) | Stream, grouped KV heads, query heads, RoPE pairs, VO coordinates | RMSNorm gamma folding plus QK/VO balancing | Signed permutations, paired rotations, optionally orthogonal stream transforms |

Across these recipes, the objectives are `euclidean`, `diagonal_fisher`, and
`relative_fisher`. Solver steps are `lap`, `sinkhorn`, and `procrustes`, subject
to the objective and transform-family compatibility described on the algorithm
page.

## Exactness boundary

`align` models only transformations encoded by a recipe and its graph. A
symmetry that exists for one activation, normalization placement, tensor layout,
or residual topology may not exist for another. Recipe validation and function
invariance tests are therefore part of the theory contract, not merely input
checking. Semi-permutations, general invertible transforms, width-changing
maps, and task-loss-based matching are not implemented.
