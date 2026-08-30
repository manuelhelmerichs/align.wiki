# Theory and concepts

## Why weight samples need alignment

Neural-network parameters are not unique coordinates for functions. Reordering
hidden units, rescaling positively homogeneous channels, or changing a basis in
a compatible circuit can leave the realized function unchanged. A posterior in
parameter space therefore contains symmetry-related modes even when its
function-space behavior is simple.

Let a symmetry group $G$ act on parameter space $\Omega$ without changing
$f_\theta$. The orbit

```math
[\theta] = \{g\cdot\theta : g\in G\}
```

contains functionally equivalent networks. `align` maps posterior samples to
comparable representatives of these orbits before weight-space statistics or
downstream generative models are applied.

## Vocabulary

- **Symmetry** — A transformation of parameters that preserves the represented
  function in the architecture and parameterization under consideration.
- **Symmetry group** — One independently transformable feature set, such as the
  hidden units of an MLP layer, channels in a convolutional stream, attention
  heads, or paired RoPE coordinates.
- **Orbit** — All parameter values reachable from one sample using modeled
  symmetries.
- **Canonicalization** — A deterministic, reference-free map that chooses one
  representative from a continuous symmetry orbit. In `align`, this removes
  exact positive scale symmetries.
- **Matching** — A reference-dependent optimization that chooses discrete or
  matrix-valued transforms so a target sample is close to a reference under an
  objective.
- **Alignment** — The complete post-processing pipeline. The usual order is
  `canonicalize` then `match`: first remove scale degrees of freedom, then
  solve the remaining correspondence problem.
- **Recipe** — Architecture-specific discovery and graph construction. A recipe
  translates a parameter tree and optional topology metadata into a
  `SymmetryGraph`.
- **Symmetry graph** — The common representation consumed by canonicalization
  and matching. It records groups, logical tensors, bound axes,
  producer/consumer roles, typed constraints, and components.
- **Component** — A named selection unit containing one or more symmetry
  groups, such as an MLP chain or an attention block.
- **Reference and barycenter** — Matching begins from a selected posterior
  sample. With multiple barycenter passes, later passes use the mean of the
  previously aligned population as the new reference.

## Canonicalization

For a positively homogeneous activation $\phi(\alpha x)=\alpha\phi(x)$ with
$\alpha\gt0$, one hidden channel can be divided on its producing side and
multiplied on every consuming side without changing the network. `align`
represents these factors in `ScaleState` and applies them through the same graph
bindings used for matching.

Two strategies are available for dense chains and conv stacks:

- `balanced` (default) equalizes each channel's dividing-side and
  multiplying-side energies. Over log-scales the orbit norm is a sum of
  exponentials of affine functions -- convex -- and the balance condition is its
  stationarity condition, so `balanced` is the unique
  minimum-total-squared-norm representative of the positive scale orbit.
  Attention-circuit and RMSNorm-circuit balancing follow the same principle.
- `unit_norm` fixes each channel's producer energy to 1 (incoming norm for
  dense units, joint producer energy for conv groups). It is useful when that
  specific canonical slice is desired, but may distort posterior geometry more
  than balancing: it inflates clouds whose true producer norms are far from 1.

For conv stacks the dividing side is the set of scale-carrying producers (norm
affine parameters, or bare conv kernel column plus bias) and the multiplying
side is the power-1 consumer bindings. When every conv feeds a normalization
layer, both energies depend only on the group's own scale, so balancing is
one-shot for any residual topology; bare-conv chains and residual cycles couple
neighboring groups and converge through the same convex fixed point (unlike
`unit_norm`'s one-shot producer fold, which rejects bare-conv residual cycles).
Near-zero channels use the configured `degenerate_channels` policy:
`preserve`, `zero_outgoing`, or `canonical_vector`.

## Probability-preserving post-processing

Classification heads carry one more useful transformation that is *not* a
symmetry of the network function: adding the same vector to every class column
of the head kernel (and the same constant to every bias entry) shifts all
logits by a common per-input amount, which the softmax removes. Predictive
probabilities are exactly invariant; logits are not. The opt-in
`center_softmax_head` pipeline stage picks the zero-mean-class-column
representative -- the minimum-norm point of the translation orbit -- and is kept
outside the exact-logit `canonicalize` stage precisely because it changes
logits. Do not enable it for regression heads.

## Matching

For an MLP kernel stored as `(in_dim, out_dim)`, hidden permutations act as

```math
W_\ell' = P_{\ell-1}W_\ell P_\ell^\top,\qquad b_\ell'=P_\ell b_\ell.
```

The same principle extends to convolutional channels, residual ties, attention
heads and intra-head circuits. `TransformState` stores the current hard or
relaxed transforms. Matching alternates group updates according to an explicit
solver schedule; see [Matching objectives and solvers](Matching-objectives-and-solvers).

## Supported architecture and algorithm matrix

| Recipe (`architecture.family`) | Structural symmetries | Canonicalization | Matching transforms |
|---|---|---|---|
| [`mlp`](Architecture-MLP) | Hidden-unit channels | Dense `balanced` or `unit_norm` | Permutations |
| [`convnet`](Architecture-ConvNet) | Conv channels, flatten boundary, dense hidden units | Conv-stack `balanced` or `unit_norm` over all groups | Permutations |
| [`residual_convnet`](Architecture-Residual-ConvNet) | Residually tied channels, conv/FRN/BN/dense axes | Conv-stack `balanced` or `unit_norm` for exact post-norm or bare-conv scales | Permutations |
| [`layernorm_mha_transformer`](Architecture-LayerNorm-MHA-Transformer) | Global stream, FFN units, heads, QK and VO coordinates | Attention circuit balancing | Permutations and signed permutations |
| [`rmsnorm_gqa_rope_transformer`](Architecture-RMSNorm-GQA-RoPE-Transformer) | Stream, grouped KV heads, query heads, RoPE pairs, VO coordinates | RMSNorm gamma folding plus QK/VO balancing | Signed permutations, paired rotations, optionally orthogonal stream transforms |

Across these recipes, the objectives are `euclidean`, `diagonal_fisher`, and
`relative_fisher`. Solver steps are `lap`, `sinkhorn`, and `procrustes`, subject
to the objective and transform-family compatibility described on the algorithm
page. The current Sinkhorn relaxation is a Birkhoff-polytope relaxation of
plain permutations only; signed, rotary, and orthogonal groups must use hard
LAP or Procrustes steps. Soft transports are uncertainty diagnostics, not
function-preserving output alignments.

## Exactness boundary

`align` models only transformations encoded by a recipe and its graph. A
symmetry that exists for one activation, normalization placement, tensor layout,
or residual topology may not exist for another. Recipe validation and function
invariance tests are therefore part of the theory contract, not merely input
checking. Semi-permutations, general invertible transforms, width-changing
maps, and task-loss-based matching are not implemented.

## Documented non-goals

The following candidate symmetries were analyzed during the coverage work and
deliberately left unmodeled. They are recorded here so their absence reads as
a decision, not an omission:

- **GELU FFN hidden-unit scales.** GELU is not positively homogeneous, so FFN
  hidden units in transformer blocks carry no per-channel scale symmetry.
  Only permutations are modeled there.
- **Per-channel residual-stream scales under LayerNorm.** LayerNorm's
  mean-subtraction and variance division leave only a two-parameter global
  symmetry of the stream (a shared scale and shift), not a per-channel
  diagonal one. A per-channel stream scale changes the function; the stream
  groups therefore stay at identity in the LayerNorm canonicalization plan.
- **FRN/BN pre-normalization gauge at finite epsilon.** Rescaling a conv
  kernel that feeds FRN or BatchNorm looks like a symmetry only in the
  $\varepsilon \to 0$ limit. Numerically it is confirmed *not* to be one:
  rescaling the pre-norm kernel drifts the function by ~0.5 at
  $\varepsilon = 0.5$. The exact modeled action is the post-normalization
  affine symmetry; pre-norm tensors are bound with `scale_power: 0` (they
  permute, but never scale).
- **Non-diagonal GL/orthogonal circuit symmetries under LayerNorm stacks.**
  The exact attention-circuit symmetry canonicalized and matched here is the
  positive diagonal one (plus signed permutations); general invertible or
  orthogonal circuit transforms under LayerNorm are out of scope. Orthogonal
  *stream* transforms exist under RMSNorm and belong to the RMSNorm recipe's
  transform families, not to the LayerNorm plan.
