# Realistic build review pilot — 2026-12-01

The native Java 26.3 pilot contains 90 screenshots: 30 complete scene recipes, each captured as full blocks, structural details and decorative details. Every tier contains 18 exterior and 12 interior scenes. Matched tiers retain the camera and time of day; 15 scenes use morning and 15 afternoon.

The preserved local artifact root is `workspace/artifacts/reconstruction-fixtures/realistic-build-review-v1-final` in the Minecraft workspace. It contains the frozen plan, recipe snapshot, native PNGs, camera files, live block readbacks, hash receipts, launch logs and three contact sheets. Generated assets and raw feedback are excluded from Git.

## Verification

- Native capture finished with 90 planned and 90 verified frames at 1440×900.
- The full Python suite passed 32 tests, covering tier separation, matched framing, enclosed interior cameras, roof support, tabletop support, native camera/readback rejection and the optional world-ground offset.
- Earlier smoke captures exercised exterior and interior scenes at both lighting times. Visual inspection led to roof backing, seated roof trim, supported tabletops, improved exterior framing and continuous ground before this final capture.
- The review UI was tested for accept-and-advance, reject/reasons/notes, reload persistence, filters, JSON download and summary copy. The test download contained the expected two test decisions and palette note.
- The protected Vercel staging deployment returned HTTP 200 for its manifest and a native image. Both downloaded files matched their local SHA-256 hashes.
- The independent read-only audit verified all 90 receipts, dimensions, source/export hashes and exact decoded pixel equality (maximum delta 0), plus matched cameras and lighting across each scene's three tiers. All contact sheets and six representative furnished interiors were inspected; no blocking geometry or visibility issues were found.

## Frozen inputs

| Input | SHA-256 |
| --- | --- |
| Java client | `4508d006323f24fa02876310c192d739af56516eb259000ac50f0909a68c9a2d` |
| Recipe | `4f53096f0bc447ebc27a624b1216e7f805dd6f57b27de5dc31cc1ad06ccefca0` |
| Capture runner | `9c268454e068b206376704798f4524f9690a8d92babd99d6f2e8e7c08e4986d5` |
| World generator | `5ada4ef801bd41eb982ee27d352ea48d0643f31aace4ec80ccd58ee4b8e4c5c7` |
| Served manifest | `f722390773094cea57bba41332ff0dbaee8e33b1dc75957d18f6dbb9776b2ec5` |

The review frontend source is `minecraft-reconstruction-review` commit `d55804c492b577bf73d33f7a3522902efd3a7a68`. The static bundle contains lossless WebP images totaling 53,974,198 bytes. Its Vercel deployment ID is `dpl_4WoQ6NibjhuQxmNCjyCDmMPjBnYm`.

These images are a human curation pilot. They have no training admission, visibility labels or new train/test split. Human decisions must guide recipe revisions before a full dataset rebuild.
