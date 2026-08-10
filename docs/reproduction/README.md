# VIKI-R reproduction evidence

This directory versions the small, reviewable part of the local VIKI-R 3B
reproduction. Large checkpoints, predictions, datasets, and videos remain on
vepfs and are identified by path, size, and SHA256 in
`ARTIFACT_MANIFEST.json`.

## Scope

- `VIKI_R_NATIVE_REPRODUCTION_REPORT.md` reports the native L1/L2/L3 benchmark
  training and full-split inference results.
- `ARTIFACT_MANIFEST.json` binds the report to the retained dataset manifest,
  formal checkpoints, evaluation outputs, and visualization videos.
- `STORAGE_CLEANUP_20260810.md` records the three deliberately pruned one-step
  smoke checkpoints.
- `verify_artifacts.py` checks the manifest against the current filesystem.

This branch contains native reproduction evidence only. It establishes
benchmark-level activation, symbolic planning, and 2D trajectory prediction;
it does not establish robot task success. Execution-system implementation and
its claims belong to a separate VIKI-Exec branch and are not dependencies of
this report or manifest.

## Verification

Fast metadata verification:

```bash
python docs/reproduction/verify_artifacts.py --metadata-only
```

Full verification, including all recorded model-shard hashes:

```bash
python docs/reproduction/verify_artifacts.py
```

The full command reads roughly 24 GB of retained model shards. Relative paths
in the manifest resolve from the repository root; vepfs paths are absolute.

The formal `test.parquet` files were used as validation during GRPO. Therefore
the recorded metrics are same-split repository metrics, not untouched-holdout
generalization estimates.
