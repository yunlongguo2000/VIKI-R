# VIKI-R storage cleanup record (2026-08-10)

## Scope and decision

The user explicitly authorized cleanup of unused intermediate artifacts before
the next reproduction task.  This cleanup is intentionally limited to three
one-step GRPO smoke checkpoints.  Their run contracts, results, logs,
manifests, and evidence files remain in place.

No active VIKI-R, VERL, vLLM, training, or GPU process was found before the
cleanup.  The formal L1/L2/L3 checkpoints and all datasets, reports, videos,
and source repositories are out of deletion scope.

## Deleted objects

| Level | Exact path | Pre-delete bytes | Files | Pre-delete inode |
| --- | --- | ---: | ---: | ---: |
| L2 smoke | `/vepfs-mlp2/c20250510/250404002/projects/MARS-EAI/outputs/reproduction/REPRO-2/P11_grpo/viki_r_3b_l2_grpo_smoke8_20260807T151600Z/output/global_step_1` | 46,302,258,068 | 13 | 17,668,191,912 |
| L3 smoke | `/vepfs-mlp2/c20250510/250404002/projects/MARS-EAI/outputs/reproduction/REPRO-2/P13_grpo/viki_r_3b_l3_grpo_smoke8_20260809T095516Z/output/global_step_1` | 46,302,258,068 | 13 | 17,672,020,473 |
| L1 smoke | `/vepfs-mlp2/c20250510/250404002/projects/MARS-EAI/outputs/reproduction/REPRO-2/P15_grpo/viki_r_3b_l1_grpo_smoke8_20260809T100800Z/output/global_step_1` | 46,302,258,132 | 13 | 17,525,253,463 |

Total deleted payload: **138,906,774,268 bytes (129.36 GiB)**.

The retained checksum/manifests document the historical file identities.  A
future checksum verification that includes these deliberately pruned shard
paths will correctly report them as missing; that is expected and should be
interpreted together with this cleanup record.

## Superseding retained checkpoints

- L2: `P12_grpo/viki_r_3b_l2_full15_20260807T154023Z/analysis/hf_step420`
- L3: `P14_grpo/viki_r_3b_l3_full2_20260809T100254Z/analysis/hf_step12`
- L1: `P18_grpo/viki_r_3b_l1_full5_successor_20260809T133819Z/analysis/hf_step155`

All three paths are rooted below
`/vepfs-mlp2/c20250510/250404002/projects/MARS-EAI/outputs/reproduction/REPRO-2/`
and were verified present before deletion.

## Retained evidence

- P11: `P11_CONTRACT.md`, `P11_RESULT.md`, `COMPLETE.md`,
  `OUTPUT_MANIFEST.tsv`, `SHA256SUMS`, and logs.
- P13: `P13_CONTRACT.md`, `evidence/DATA_FIXTURE_MANIFEST.json`,
  `evidence/SHA256SUMS`, and logs.
- P15: `P15_CONTRACT.md`, `evidence/DATA_FIXTURE_MANIFEST.json`, and logs.

## Other cleanup and source preservation

- Removed local Python/test caches under `VIKI-R/` only.
- Preserved the machine-local `RoboFactory-VIKI/data/viki` dataset symlink and
  its vepfs target; `RoboFactory-VIKI/` is now ignored by the VIKI-R repository.
- Preserved older SFT runs and all formal GRPO runs pending a separate lineage
  review; no broad wildcard deletion was used.
- This record covers native-reproduction storage only; execution-system source
  changes and their tests are intentionally outside its scope.

## Verification result

Status: `COMPLETE`

- All three exact `global_step_1` paths are absent.
- REPRO-2 changed from 669,300,593,700 bytes (`du -sh`: 624G) to
  530,393,819,432 bytes (`du -sh`: 495G), an exact reduction of
  138,906,774,268 bytes.
- The P12/L2, P14/L3, and P18/L1 formal Hugging Face checkpoint directories
  remain present.
- The sampled P11/P13/P15 contracts/results remained present after cleanup.
- `VIKI-R` is clean on `main`, three commits ahead of `origin/main`; no push was
  performed.
