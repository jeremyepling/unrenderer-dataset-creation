# Glass greenhouse follow-up — 2026-12-01

`timber-glass-greenhouse-v2` replaces the previous greenhouse recipe with a low 11×15 glass building. A mixed masonry plinth carries oak posts and four rafter frames. The glass roof rises two blocks to its ridge; a central entrance and aisle separate two planting beds. Structural and decorative tiers add a door, trim, a bench, plants and lanterns.

The other 29 scene recipes and all their cameras compare exactly with the previous revision. Existing capture artifacts remain unchanged.

## Native evidence

Local artifact root: `workspace/artifacts/reconstruction-fixtures/realistic-greenhouse-review-v2` in the Minecraft workspace. Six native Java 26.3 frames cover tiers 0/1/2 at morning and afternoon. All share the same normalized camera, with only the stable tier page offset changing. The review dataset ID is `realistic-greenhouse-review-v2`.

The native verifier reports 6 planned and 6 verified. Independent audit checked receipts, block states, image hashes and 1440×900 dimensions. Every exported lossless WebP matches its native RGB pixels exactly. All six views were visually inspected for complete glazing, roof support and plausible detail placement. No blocking issue was found.

The full dataset test suite passed 33 tests, including seven recipe checks. The review app's ten existing route tests passed with the archived reconstruction fixture path supplied. Browser verification confirmed the new page's six-image queue, tier filter and navigation.

## Publication

- Follow-up route: `https://minecraft-dataset-review.vercel.app/greenhouse-review/`
- Deployment: `dpl_8efGNS3v3it5ivVeUcogptZDf2jA`
- Review UI source: `a7207b8` in `minecraft-reconstruction-review`.
- New manifest SHA-256: `75fc791f17cad3e70c74aefbfd26a36b11ee16f204ab8b1a67fc310677c5e198`
- Recipe SHA-256: `06bf23222921bf46504634214725e5fac6b350a9e50b07e334167dcd168ca36e`
- Capture runner SHA-256: `3d1f2846ccb2816107cc4f1e3369b58d812dd93dea133fa713f5a89cb315059b`

Authenticated hosted downloads of the new page, manifest and representative image matched the staged files byte for byte. The original `/dataset-review/` manifest retains SHA-256 `f722390773094cea57bba41332ff0dbaee8e33b1dc75957d18f6dbb9776b2ec5`; all 90 original image files are unchanged. Each round has a separate feedback namespace. Human feedback is retained privately outside Git and deployment assets.

This remains a curation review, without training labels or a full dataset rebuild.
