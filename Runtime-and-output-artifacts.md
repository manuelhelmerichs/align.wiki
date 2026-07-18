# Runtime and output artifacts

## Manifest and resume state

`SampleManifest` scans chain directories, parses trailing integer chain/sample
IDs, applies selection filters, records the reference, and hashes relative paths
plus selection metadata and sample format. Memory-mapped sidecars allow worker
processes to share the manifest efficiently.

`RunState` records config and manifest digests, stage/runtime metadata, elapsed
time, and a processed bitmap. Resume rejects a manifest mismatch. A config
digest mismatch requires `--ignore-config-mismatch`; runtime tuning and the
output path are intentionally outside that digest. Artifact checksums can be
validated before completed records are skipped.

## Execution

`AlignmentRunner` loads the reference, prepares stage executors, and chooses
sequential, batched, or worker-process execution. Pure Sinkhorn final schedules
can batch targets. Sequential pipelines also prefetch one sample ahead.
Deterministic worker exceptions fail immediately; process deaths and heartbeat
timeouts are retried only up to `runtime.max_worker_retries` per sample.
Completed scratch artifacts are validated and atomically committed by the
parent.

Accelerator workers default to one process per visible device. Device sharing
requires `runtime.allow_device_sharing: true`; CUDA workers see their assigned
physical device as local ordinal 0. `runtime.worker_threads` bounds BLAS/OpenMP
threads inside each process. Explicit `force_gpu` is fail-loud when no usable
GPU exists.

Multiple barycenter passes preprocess canonicalization/softmax stages once,
reuse the prepared match graph/objective/solver, and retarget it between passes.
The next reference mean is accumulated online. Temporary state holds
non-final matching populations for the stability comparison; only the final
pass commits public match outputs.

`--validate-only` runs the same side-effect-free preflight as a real run: it
loads the reference, builds and validates every graph/objective/solver, and
reports stage plans, backend phases, batchability, tensor shapes, and reference
bytes without creating run state or output directories. `--dry-run` uses the
same prepared executors before writing its run summary.

On Apple MPS, `runtime.mps_async_dispatch` explicitly selects the plugin's
asynchronous (`true`) or synchronous (`false`) dispatch mode. It defaults to
unset so align never enables an experimental backend policy silently.

## Output layout

```text
<output_dir>/
  aligned_samples/
  transforms/
  scales/
  stage_outputs/
    <stage>/
  state/
    sample_manifest.json
    sample_manifest.records.npy
    sample_manifest.paths.bin
    sample_manifest.treedef.pkl
    sample_manifest.tree_path.txt
    run_state.json
    processed_bitmap.bin
    artifact_checksums.npy
    sample_diagnostics/
    scratch/
  summary.json
  sample_diagnostics.json
```

`aligned_samples` mirrors selected sample paths and contains a copied tree
definition. `transforms` is present when matching runs; ordinary permutations
are `int32` gather-index vectors, signed permutations are compact
`(indices, signs)` integer pairs, and paired rotations or general orthogonal
transforms are `float32` matrices. Artifact metadata declares the
representation explicitly. `scales` is present when canonicalization runs and
is keyed by stable graph IDs. `stage_outputs` is emitted only when intermediate
saving is enabled for a multi-stage pipeline.

`summary.json` describes the run and static stage configuration.
`sample_diagnostics.json` aggregates manifest-ordered per-stage diagnostics.
Matching retains final objective, convergence/iteration data, and optional
ambiguity/history fields; static objective/schedule configuration is hoisted to
`summary.json`. A resume with every sample committed but missing final summaries
rebuilds these files and marks the run complete.

Sample, scale, and transform checksums are accumulated while NPZ bytes are
written, avoiding a second full read. Resume validation still deliberately
rereads committed artifacts when enabled. File-backed and inline Fisher/Gram
objective data are content-hashed into the configuration identity.
