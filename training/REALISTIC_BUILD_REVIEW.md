# Realistic build curation pilot

This pilot lets Jeremy review building realism, coordinated material variety and decoration before a larger dataset rebuild. It is separate from the frozen V1 corpus and does not train a model or change its splits.

The recipe contains 30 complete scenes: 18 exterior structures and 12 furnished interiors. Each has three matched versions, producing 90 review images:

1. Full-cube construction, including appropriate full-cube workstations and bookshelves.
2. Structural detail: stairs, slabs, fences, gates, doors and trapdoors, on the building and in the foreground.
3. Decorative detail: the structural version plus appropriate plants, vines, lanterns and other small objects.

Palettes use related materials deliberately: mixed gray masonry, warm timber and sandstone, dark stone, brick and pale walls, and restrained accent materials. The same scene retains its palette, camera and time of day across all three versions. Morning and afternoon are balanced across scenes. Exterior buildings have complete roofs. Interiors use an interior camera in an enclosed room; walls and ceilings are not removed for the screenshot.

## Capture

Use Python with the repository requirements, JDK 25 and installed vanilla Java 26.3. The existing native runtime opens a scripted Minecraft client, moves its own camera and captures the game's framebuffer without desktop input. Run it through the workspace `Invoke-MinecraftCheck.ps1 -Kind ScriptedClient` launcher.

```powershell
# First check both real lighting conditions on exterior and interior examples.
python -m training.realistic_build_review capture --out runs/realistic-smoke `
  --scene oak-field-cottage --scene farmhouse-kitchen --lighting both --batch-size 12

# After inspecting smoke images, freeze and capture the 90-image pilot.
python -m training.realistic_build_review capture --out runs/realistic-review --batch-size 15
python -m training.realistic_build_review verify --out runs/realistic-review
python -m training.realistic_build_review export --out runs/realistic-review `
  --destination runs/site/dataset-review
```

Repeat the same capture command to resume. Completed frames are checked against receipts and skipped. Recipe, capture script, world generator and client changes require a fresh destination, so changed inputs cannot silently mix into a frozen pilot. `stop-capture` in the output root stops between batches. A native launch keeps its private world, logs and capture receipts under `batches/`.

The pilot places continuous terrain at y=66. This keeps the two buried foundation layers in the surface chunk section; fully buried sections have no rendered mesh and cannot satisfy the existing native mesh-readiness check. The shared world generator retains its original y=64 default for existing callers.

Each frame preserves `rgb.png`, actual camera, live world readback and a receipt with SHA-256 hashes. Native validation checks camera position and rotation, FOV, resolution, weather, lighting, block identities and authored properties; reconciled neighbor properties are retained. The public review bundle contains lossless WebP copies, a manifest and UI assets. Private world files and readback are not deployed.

These are **curation candidates, not admitted training examples**. Pixel ownership/visibility labels and frozen family splits must be generated and audited before any accepted recipe enters training. In particular, an interior view cannot use the exterior whole-building framing rule. Geometry behind the visible surfaces remains unknown to a future predictor.

## Review interface

The companion `minecraft-reconstruction-review` repository owns `dataset-review/`. Stage its HTML/CSS/JS next to the generated manifest/images and deploy that small bundle to Vercel. Feedback is saved in the reviewer's browser, with image hashes to prevent applying it to changed images. Download JSON or copy the feedback summary to return decisions for the next recipe revision. Raw human feedback should not be committed to a public repository.

The full rebuild is intentionally deferred until the user reviews this pilot.

See the [90-image pilot receipt](../evidence/realistic-build-review-v1.md) for captured inputs and validation.

## Focused greenhouse follow-up

The replacement `timber-glass-greenhouse-v2` uses a low glass roof, timber framing and a masonry base. Capture the three tiers at both lighting times as a separate review identity:

```powershell
python -m training.realistic_build_review capture --out runs/greenhouse-review-v2 `
  --scene timber-glass-greenhouse-v2 --lighting both `
  --dataset-id realistic-greenhouse-review-v2 --title "Glass greenhouse review"
python -m training.realistic_build_review export --out runs/greenhouse-review-v2 `
  --destination runs/site/greenhouse-review
```

The new page can share a deployment with the original `/dataset-review/` bundle. Preserve the original image IDs, hashes and dataset ID, and use `/greenhouse-review/` for the focused follow-up. Keep imported human decisions privately alongside the original capture artifacts.

See the [six-frame greenhouse receipt](../evidence/realistic-greenhouse-review-v2.md) for validation and publication.

## V2 training smoke

Use the native capture launcher for RGB. The label command works offline and checks all distinct block states before rasterizing. It writes one summary and a machine-readable report for unsupported models. Re-run with the same output to reuse completed label receipts.

```powershell
python -m training.realistic_build_review capture --out runs/v2-training-smoke `
  --scene timber-glass-greenhouse-v2 --scene farmhouse-kitchen `
  --lighting noon-paired --batch-size 12 --dataset-id v2-training-smoke
python -m training.realistic_pilot_labels --source runs/v2-training-smoke `
  --out runs/v2-training-smoke-labels
```

The smoke captures three tiers for each scene at noon and one secondary exposure, using the V1 clock values. Preserve the capture plan, fixture, inputs and actual camera/readback receipts for future shader replays. The first smoke identified 15 unsupported states. The replacement capture records native model offsets and face skips. The realistic label path handles binary cutout glass, rotated plant planes, coplanar grass overlays, and lantern animations with a fixed alpha mask. All 12 replacement frames labeled successfully, with identical ownership and depth maps within each lighting pair.

## V2 training pilot

```powershell
python -m training.realistic_build_review capture --out runs/v2-training-pilot `
  --training-pilot --batch-size 36
python -m training.realistic_pilot_labels --source runs/v2-training-pilot `
  --out runs/v2-training-data --workers 4
```

The frozen cohort uses 16 training layouts and six validation layouts with disjoint families. Each layout has three detail tiers, three views, and a noon/secondary pair. The label renderer clips nearby interior faces against the native camera's 0.05-block near plane. The label command writes native RGB, ownership/depth, frame receipts and the `train.json` and `validation.json` snapshots consumed by Unrenderer. Use `--completed-only` to label verified batches while capture is running. The split manifests are published to the output directory only after all 396 frames have labels. Keep the native capture root for shader replay.
