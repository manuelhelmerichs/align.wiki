# Alignment instrument study

## Question

Which objective, solver, canonical form, anchor policy, and temporal policy
should define the production symmetry-removal instrument?

## Result

Use balanced canonicalization and two-pass Euclidean linear-assignment (LAP)
matching to a chain-mean barycenter. When aligned weights feed temporal MCMC
diagnostics, fit one fixed transform per chain rather than rematching each draw.
All registered acceptance gates passed.

## Why this belongs to `align`

The estimand is alignment quality, not sampler quality. MILE and SMILE produced
the posterior samples, but they are external benchmark data in the same sense
as a fixed image or language corpus: their content fingerprints define the
inputs and the sampler is not an `align` dependency.

The complete frozen record ships in
`align/benchmarks/data/alignment_instrument/`. `protocol.json` retains all 128
cell definitions, campaign fingerprints, seeds, factors, and source revisions;
`summary.json` retains every measured cell, method-grid and phase-diagram row,
resource measurement, and acceptance decision. Only machine-local paths were
removed. This historical result is not rerun in CI and is not silently updated
when the library changes.

Live posterior benchmarks remain sampler-agnostic. They accept any experiment
directory that follows the input artifact contract. Function-space metrics use
the explicit `--evaluator module:function` seam because only the producer can
rebuild its model and data.

## Protocol

- A 48-cell selection grid crossed balanced versus unit-norm forms, Euclidean
  versus diagonal-Fisher costs, LAP versus Sinkhorn, and one versus two
  barycenter passes on independent Airfoil, Bikesharing, and Energy campaigns.
- Confirmation covered reference MLPs, ResNet-7/CIFAR-10, independent
  validation campaigns, an exact planted ResNet orbit, architecture coverage,
  and a 60-cell noise phase diagram.
- Acceptance required function drift below \(10^{-4}\) for UCI and \(10^{-3}\)
  for ResNet-7, planted recovery at least 0.8, planted anchor residual at most
  0.25, and the registered method on the cost--quality frontier.

## Measurements

The registered method was observed and non-dominated. Across the three
selection campaigns its mean anchor residual was 0.525 with mean runtime 4.65
seconds. Balanced alternatives occupied the useful residual range
0.525--0.549; unit-norm alternatives were much worse at 3.04--3.78. Sinkhorn
added time without improving the frontier.

The exact planted ResNet orbit was recovered perfectly: recovery 1.000, anchor
residual \(1.83\times10^{-4}\), and maximum function drift
\(1.72\times10^{-5}\). Across every production cell the maximum observed
function drift was \(7.20\times10^{-5}\), inside the registered architecture
tolerances. The symmetry graph bound more than 99.8% of coordinates on each
architecture; the unbound coordinates were output or non-transform
parameters.

Real-chain anchor residuals remained 0.37--0.56. This is not a solver failure:
unlike the planted orbit, independently sampled basins are not expected to be
identical after symmetry removal.

## Interpretation

The instrument is valid for comparison: it removes modeled nuisance while
preserving functions. It does not assert that aligned weights are posterior
draws under the original prior, that units have reference-independent
identities, or that different chains converged to one basin.
