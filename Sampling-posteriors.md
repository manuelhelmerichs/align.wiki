# Sampling posteriors

The repository bundles a sampler for producing real posterior weight-sample
experiments in the top-level [`sampling/`](https://github.com/manuelhelmerichs/bnn-posterior-samples/tree/main/sampling)
package, based on [EmanuelSommer/SMILE](https://github.com/EmanuelSommer/SMILE).

## Running experiments

Everything runs from the repository root:

```bash
uv run python -m sampling --help
uv run python -m sampling -c configs/sampling/uci_benchmarks/tabular_regr_mile.yaml -d 10
uv run python -m sampling \
    -c configs/sampling/rmsnorm_gqa_rope_transformer/cfg_char_smile.yaml -d 4
uv run python -m sampling \
    -c configs/sampling/uci_benchmarks/tabular_regr_psmile_naive.yaml \
    -d 10 -s configs/sampling/uci_benchmarks/uci_search_config.yaml
uv run python -m sampling.pool_results --dir runs/uci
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

- Experiment configs: [`configs/sampling/`](https://github.com/manuelhelmerichs/bnn-posterior-samples/tree/main/configs/sampling)
  (`uci_benchmarks/`, `img_classification/`, `nanogpt/`), directly usable to
  recreate the upstream SMILE experiments. Files with a `saving_dir` key are
  full experiment configs; the others are search trees for `-s`.
- Data: UCI regression tables in `data/uci/`, char-level Shakespeare in
  `data/shakespeare/` (both tracked in git); torchvision image datasets
  download to `data/generated/` on first use.
- Image and HuggingFace/BPE text experiments need the optional dependency
  extra: `uv sync --extra dev --extra sampling`.
- Results land in the config's `saving_dir` (`runs/...` for the bundled
  configs). `runs/` holds sampler campaign output, which is the *input* to
  `align` and to the experiments; `results/` is reserved for experiment output.

## Producing input for align

Sampler output is exactly the [input artifact contract](Input-artifact-contract)
`align` consumes: `samples/<chain_id>/sample_<n>.npz` with a pickled
`tree_sampling` PyTree definition. Point an align config at the experiment
directory:

```yaml
paths:
  experiment_root: runs/uci/tabular_meanreg_mile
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
| `RMSNormGQARoPETransformer` | `rmsnorm_gqa_rope_transformer` |

For independently initialized chains (real symmetry displacement between
chains) keep the default warmstart, which trains each deep-ensemble member
from its own random initialization; `permutation_warmstart: true` additionally
permutes warmstart members to start chains from known-symmetric copies.
