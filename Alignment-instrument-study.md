# Alignment instrument study

## Question and decision

The study selected the symmetry-removal instrument used to compare posterior
weight samples. The registered choice is:

- balanced scale canonicalization;
- Euclidean permutation cost solved by linear assignment (LAP);
- a two-pass barycenter of chain means;
- one transform fitted per chain and held fixed across its draws.

The fixed-per-chain policy is essential when the aligned sequence is used for
temporal MCMC diagnostics: fitting a new permutation to every draw can create
label switches that are artifacts of the alignment procedure.

## Instrument

Let \(\theta_{ks}\) be draw \(s\) from chain \(k\), and let
\(c(\theta)\) remove continuous scale symmetries. The chain anchor is

\[
a_k=\frac{1}{S}\sum_{s=1}^{S}c(\theta_{ks}).
\]

Starting from \(r^{(0)}=a_1\), one barycenter update fits a symmetry
\(g_k\in G\) for every chain and averages the aligned anchors:

\[
g_k^{(t)}=\arg\min_{g\in G}\left\|r^{(t)}-g\!\cdot\!a_k\right\|_2^2,
\qquad
r^{(t+1)}=\frac{1}{K}\sum_{k=1}^{K}g_k^{(t)}\!\cdot\!a_k.
\]

The selected two-pass procedure fits once to \(r^{(0)}\), forms
\(r^{(1)}\), refits, and applies the final transform to every draw in the
chain:

\[
\widetilde\theta_{ks}=g_k\!\cdot\!c(\theta_{ks}).
\]

Function preservation was measured by

\[
D_\infty=\max_{k,s,x}\left|f_{\widetilde\theta_{ks}}(x)
-f_{\theta_{ks}}(x)\right|.
\]

The reported anchor residual is the cross-chain spread of the first retained
draw after treatment, normalized by its untreated spread:

\[
R=\frac{\left[K^{-1}\sum_k\|\widetilde\theta_{k1}
-\overline{\widetilde\theta}_{\cdot1}\|_2^2\right]^{1/2}}
{\left[K^{-1}\sum_k\|\theta_{k1}-\overline\theta_{\cdot1}\|_2^2\right]^{1/2}}.
\]

Smaller \(R\) means that more cross-chain variation was identified as modeled
symmetry. It need not approach zero for independently sampled posterior basins.

## Experimental design

The frozen production protocol contains 128 cells:

- 48 selection cells: 3 independent UCI MLP campaigns crossed with 2
  canonical forms, 2 objectives, 2 solvers, and 1 or 2 barycenter passes;
- 60 noise cells: 6 UCI campaigns crossed with relative noise
  \(\{0,0.01,0.03,0.1,0.3\}\) and empirical or isotropic noise;
- 20 confirmation cells covering reference UCI MLPs, ResNet-7/CIFAR-10,
  independent validation campaigns, width variants, temporal policies, and an
  exact planted ResNet orbit.

Acceptance required \(D_\infty\le10^{-4}\) for UCI MLPs and
\(D_\infty\le10^{-3}\) for ResNet-7, planted recovery at least \(0.8\),
planted residual at most \(0.25\), and the registered method to lie on the
measured cost--quality frontier.

## Results

All acceptance gates passed.

| Measurement | Result |
| --- | ---: |
| Registered method, mean \(R\) over 3 selection campaigns | 0.525 |
| Registered method, mean fit time | 4.65 s |
| Best other balanced-method mean \(R\) | 0.530 |
| Unit-norm method mean \(R\) range | 3.04--3.78 |
| Maximum production-cell \(D_\infty\) | \(7.20\times10^{-5}\) |
| Planted ResNet permutation recovery | 1.000 |
| Planted ResNet \(R\) | \(1.83\times10^{-4}\) |
| Planted ResNet \(D_\infty\) | \(1.72\times10^{-5}\) |

Balanced Euclidean LAP with two passes achieved the lowest aggregate residual
in the selection grid. Diagonal-Fisher costs and Sinkhorn added time without
improving that result. The symmetry graphs covered more than 99.8% of model
coordinates; the remainder consisted of output or non-transform parameters.

At relative noise 0.01 and 0.03, the mean planted-variation removal was 99.3%
and 97.8%, respectively. At 0.1 it remained 87.6% for empirical noise and
92.8% for isotropic noise. Per-draw fitting switched labels on 30--51% of UCI
transitions, whereas the fixed-per-chain instrument introduced no temporal
switches.

The instrument therefore removes the modeled nuisance transformations while
preserving functions. It does not imply that distinct posterior basins become
identical, or that aligned coordinates have a reference-independent semantic
identity.

## Reproduce

The protocol, every cell result, source revisions, and acceptance decisions
are versioned in `align/benchmarks/data/alignment_instrument/`. The release
contains all 14 input campaigns and the exact 128-example functional fixture.
No sampler repository or source dataset is required.

```bash
git clone --recurse-submodules https://github.com/manuelhelmerichs/align.git
cd align
git checkout alignment-instrument-reproducer-v1
uv sync --extra dev

mkdir -p study-assets study-inputs
gh release download alignment-instrument-study-v1 \
  --repo manuelhelmerichs/align \
  --pattern 'alignment-instrument-*' \
  --dir study-assets

cd study-assets
shasum -a 256 -c alignment-instrument-SHA256SUMS-v1.txt
for archive in *.tar.zst; do
  tar --zstd -xf "$archive" -C ../study-inputs
done
cd ..

uv run python -m align.benchmarks instrument \
  --data-root study-inputs \
  --validate-only
```

Recompute one registered-method cell first:

```bash
uv run python -m align.benchmarks instrument \
  --data-root study-inputs \
  --functional-inputs study-assets/alignment-instrument-functional-inputs-v1.npz \
  --cell-id method_grid-1862e085a35a13af \
  --output reproduced-cell.json
```

Omit `--cell-id` to recompute all 128 cells. The command compares every
non-runtime metric with the frozen result and exits nonzero if any cell differs.
The original run recorded 1.55 hours of summed fitting time; elapsed time varies
with hardware and backend.

The immutable record and downloadable assets are on the
[`alignment-instrument-study-v1` release](https://github.com/manuelhelmerichs/align/releases/tag/alignment-instrument-study-v1).
