# Unrenderer Dataset Creation

Generate native Minecraft Java 26.3 screenshots and per-pixel visible block labels. The V1 recipe defines 1,152 deterministic layouts in 48 template families, with 27,648 planned frames. Each family belongs to one split. Capture, labeling and verification run locally.

## Setup

Use Python 3.11 or later, JDK 25 and a graphical session for the scripted Minecraft client. Install Minecraft Java 26.3 and its assets beforehand. The installer can also populate a separate cache from Mojang's manifests.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m runtime.install 26.3 --destination runs/minecraft-cache
```

When using that cache, add `--minecraft-dir runs/minecraft-cache --jar runs/minecraft-cache/versions/26.3/26.3.jar` to capture and replay commands. An installed vanilla client or supported NeoForm cache can also be discovered locally. Pass `--java-home` if JDK 25 is outside PATH.

## Capture and audit

```powershell
python -m training.visible_block_capture smoke --out runs/smoke --ready-settle
python -m training.visible_block_audit runs/smoke --expected 32
python -m training.visible_block_capture capture --out runs/full --ready-settle --workers 6
python -m training.visible_block_capture status --out runs/full
python -m training.visible_block_capture resume --out runs/full --workers 6
python -m training.visible_block_audit_stream runs/full runs/full-audit --workers 4
```

Create `stop-capture` in the output root to stop at a frame boundary. The runner resumes from its frozen plan and previously verified frames. Each worker uses a private game directory. Fresh plans render morning and afternoon. The November 2026 reference dataset has a historical lighting schedule that retains some noon frames.

## Review realistic build candidates

For the separate 90-image build-design pilot, see [Realistic build curation](training/REALISTIC_BUILD_REVIEW.md). It captures matched full-block, structural-detail and decorative versions of 30 exterior/interior scenes for human review before a larger rebuild.

## Reproduce six saved shots

Point `$reference` at the original V1 dataset folder, which contains `plan.json` and `frames/`. This replays three views at morning and afternoon using the page positions from the saved plan.

```powershell
$reference = 'D:/MinecraftDatasets/visible-block-training-v1'
$views = @(
    'cloister-wall-03-v1-p0-near-frontal'
    'wraparound-gallery-03-v1-p0-left'
    'butterfly-roof-03-v1-p0-right'
) | ForEach-Object { '--id'; "$_-morning"; '--id'; "$_-afternoon" }
python -m training.replay --reference $reference --out runs/replay-six @views
```

The verified replay matched all six native RGBs, camera files and label files byte for byte. The parsed world readbacks matched all six. Only JSON key ordering differed. The output `replay.json` distinguishes the two checks. Add `--verify-only` to recheck saved output without opening Minecraft. The reference images in this replay are from the sealed split and were used solely for capture integrity. [Six-frame receipt](evidence/replay-six.json)

Run the automated checks with `python -m unittest discover -s tests`. See [Architecture](ARCHITECTURE.md) and the [MIT license](LICENSE).
