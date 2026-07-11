# Sampling posteriors

The repository bundles a sampler for producing real posterior weight-sample
experiments in the top-level [`sampling/`](https://github.com/manuelhelmerichs/align/tree/main/sampling)
package. It is a vendored port of the `src/` package of
[EmanuelSommer/SMILE](https://github.com/EmanuelSommer/SMILE) (commit
`8a54636`; ICML 2026), covering MILE/SMILE-style Bayesian deep ensembles:
frequentist warmstart, full-batch (NUTS, MCLMC) and mini-batch (SGHMC,
adaSGHMC, SGLD, SMILE variants) sampling, and evaluation. See
`sampling/README.md` for provenance and the list of local modifications.

Like `benchmarks/`, the package is repository-only and is not part of the
installed `align` distribution.

## Running experiments

Everything runs from the repository root:

```bash
uv run python -m sampling --help
uv run python -m sampling -c configs/sampling/uci_benchmarks/tabular_regr_mile.yaml -d 10
uv run python -m sampling \
    -c configs/sampling/uci_benchmarks/tabular_regr_psmile_naive.yaml \
    -d 10 -s configs/sampling/uci_benchmarks/uci_search_config.yaml
uv run python -m sampling.pool_results --dir results/sampling/uci
```

- `--phase chain_init,sampling,evaluation` re-runs selected phases; combine
  with `--folder <experiment_name>` to reuse an existing experiment.
- `-d N` runs N chains in parallel as CPU host devices
  (`xla_force_host_platform_device_count`); `n_chains` must be divisible by
  the device count.
- With `-d 1` (default) an available CUDA/MPS backend is preferred; override
  with `--platform cpu|gpu`. Platform selection goes through
  `align._jax_platforms`, so Apple Silicon MPS works out of the box.

## Configs and data

- Experiment configs: [`configs/sampling/`](https://github.com/manuelhelmerichs/align/tree/main/configs/sampling)
  (`uci_benchmarks/`, `img_classification/`, `nanogpt/`), directly usable to
  recreate the upstream SMILE experiments. Files with a `saving_dir` key are
  full experiment configs; the others are search trees for `-s`.
- Data: UCI regression tables in `data/uci/`, char-level Shakespeare in
  `data/shakespeare/` (both tracked in git); torchvision image datasets
  download to `data/generated/` on first use.
- Image and HuggingFace/BPE text experiments need the optional dependency
  extra: `uv sync --extra dev --extra sampling`.
- Results land in the config's `saving_dir` (`results/sampling/...` for the
  bundled configs).

## Producing input for align

Sampler output is exactly the [input artifact contract](Input-artifact-contract)
`align` consumes: `samples/<chain_id>/sample_<n>.npz` with a pickled
`tree_sampling` PyTree definition. Point an align config at the experiment
directory:

```yaml
paths:
  experiment_root: results/sampling/uci/tabular_meanreg_mile
  sample_format: pytree_npz
architecture:
  family: mlp
  parameter_root: params.fcn
```

The model families map to align architectures as follows:

| sampling model | align family |
| -------------- | ------------ |
| `FCN` | `mlp` |
| `LeNet` | `convnet` |
| `ResNet7`, `ResNet` (FRN) | `residual_convnet` (needs a module graph) |
| `GPT` | `layernorm_mha_transformer` |

For independently initialized chains (real symmetry displacement between
chains) keep the default warmstart, which trains each deep-ensemble member
from its own random initialization; `permutation_warmstart: true` additionally
permutes warmstart members to start chains from known-symmetric copies.
