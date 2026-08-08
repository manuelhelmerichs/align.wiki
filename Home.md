# Exploring BNN posterior samples as a data modality

`bnn-posterior-samples` explores Bayesian neural-network posterior weight
samples as a data modality. Its `align` CLI post-processes samples so that
networks which differ only by known, function-preserving symmetries become
comparable in weight space.

## Start here

- [Theory and concepts](Theory-and-concepts): vocabulary, mathematical picture,
  supported architectures, canonicalizers, objectives, and solvers.
- [Developer reference](Developer-reference): package organization and extension
  points.
- [Configuration reference](Configuration-reference): the YAML interface.
- [Input artifact contract](Input-artifact-contract): sampler output expected by
  `align`.
- [Sampling posteriors](Sampling-posteriors): the bundled SMILE/MILE sampler
  for producing real posterior weight-sample experiments.
- [Runtime and output artifacts](Runtime-and-output-artifacts): execution,
  resuming, and generated files.

## Architecture reference

These pages mirror the recipes in `align/architectures`:

- [MLP](Architecture-MLP)
- [ConvNet](Architecture-ConvNet)
- [Residual ConvNet](Architecture-Residual-ConvNet)
- [LayerNorm MHA Transformer](Architecture-LayerNorm-MHA-Transformer)
- [RMSNorm, GQA, and RoPE Transformer](Architecture-RMSNorm-GQA-RoPE-Transformer)

Algorithm details that apply across architectures live in [Matching objectives
and solvers](Matching-objectives-and-solvers).

## Scope

This wiki documents the current source tree rather than a stable public API.
`bnn-posterior-samples` is unpublished research software; prefer the checked-out
wiki revision when working with an older code revision.
