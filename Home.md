# align

`align` post-processes neural-network weight samples so that networks which
differ only by known, function-preserving symmetries become comparable in weight
space. Canonicalization removes exact continuous symmetries; matching aligns the
remaining discrete and matrix-valued ones against a common reference.

## Start here

- [Theory and concepts](Theory-and-concepts): vocabulary, mathematical picture,
  supported architectures, canonicalizers, objectives, and solvers.
- [Developer reference](Developer-reference): package organization and extension
  points.
- [Configuration reference](Configuration-reference): the YAML interface.
- [Input artifact contract](Input-artifact-contract): the sample layout `align`
  expects, independent of which sampler wrote it.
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

## Producing samples

`align` consumes samples; it does not produce them. Any sampler satisfying the
[input artifact contract](Input-artifact-contract) works. The research project
that drives this library,
[`bnn-posterior-samples`](https://github.com/manuelhelmerichs/bnn-posterior-samples),
bundles a SMILE/MILE Bayesian deep-ensemble sampler and documents it in that
repository's `sampling/README.md`.

## Scope

This wiki documents the current source tree rather than a stable public API.
`align` is unpublished research software; prefer the checked-out wiki revision
when working with an older code revision.
