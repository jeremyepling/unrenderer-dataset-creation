---
name: unrenderer-dataset-capture
description: Generate, resume, verify or reproduce native visible-block screenshots and labels in Unrenderer Dataset Creation.
---

Read [Usage](../../../README.md) and [Architecture](../../../ARCHITECTURE.md). Use deterministic scripts for bulk work.

On the Windows development machine, use `D:/MinecraftDatasets/visible-block-training-v1` as the full V1 replay `--reference`. Check for `plan.json` and `frames/` before replay. The legacy `training-datasets/visible-block-training-v1/full` junction reaches that same directory. Keep both paths read-only. Resolve the requested `--out` path before starting a capture, resume or replay and use a private destination outside the reference tree. If D is unavailable, report it instead of recreating the reference on C.

- Preserve the frozen family splits, palette assignment, original batch page numbering and admitted frame receipts. Use a new destination for replay. Validate camera, live block states, first-visible ownership and depth along with RGB.
- Use morning and afternoon for fresh captures. Existing noon exposures can serve as historical references. Keep reference truth separate from downstream predictor inputs.
- Before running the full capture, use a bounded smoke run or a replay with both lighting views. Record the client hash, exact frame IDs and verification results. Resume an interrupted dataset from its saved plan.
