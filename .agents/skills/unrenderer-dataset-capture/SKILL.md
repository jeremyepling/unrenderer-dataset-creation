---
name: unrenderer-dataset-capture
description: Generate, resume, verify or reproduce native visible-block screenshots and labels in Unrenderer Dataset Creation.
---

Read [Usage](../../../README.md) and [Architecture](../../../ARCHITECTURE.md). Use deterministic scripts for bulk work.

The full V1 reference and its legacy junction were removed from the Windows development machine. The V1 replay path in the README is historical. Verify that the supplied `--reference` contains the matching plan and frames before replay. Report missing inputs without automatically launching a replacement capture. Use a private `--out` directory outside the reference tree.

- Preserve the frozen family splits, palette assignment, original batch page numbering and admitted frame receipts. Use a new destination for replay. Validate camera, live block states, first-visible ownership and depth along with RGB.
- Use morning and afternoon for fresh captures. Existing noon exposures can serve as historical references. Keep reference truth separate from downstream predictor inputs.
- Before running the full capture, use a bounded smoke run or a replay with both lighting views. Record the client hash, exact frame IDs and verification results. Resume an interrupted dataset from its saved plan.
