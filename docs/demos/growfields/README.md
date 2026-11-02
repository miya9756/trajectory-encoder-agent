# GrowFields WebGL demo

[Documentation](../../README.md) · [Trajectory player](../../trajectory-player.md) · [Illustrated codec guide](../../codec-guide/codec-guide.pdf)

The packaged [GrowFields](https://joaquin-gajardo.github.io/growfields/) example compresses baked particles from a reduced, locally trained model on real organ-labelled plant scans. It uses the author's shared SIREN trainer from a separate local checkout: 5,000 training steps produce 2,981 persistent particles over 97 times, including organs first appearing on days 2 and 7. This is a small local demonstration, not an author checkpoint or a reproduction of the paper's accuracy.

## Build and open

Run these commands from the project root:

```bash
# Original/decoded comparison, with a separate lossless reference.
python scripts/build_growfields_demo.py --output public/growfields \
  --standalone growfields-comparison.html

# Smaller playback-only page, without the comparison reference.
python scripts/build_growfields_demo.py --output public/growfields-playback \
  --standalone growfields-playback.html --without-reference
```

Open either generated HTML file directly. Both are self-contained WebGL2 applications with no remote runtime dependencies; playback requires no Torch or neural-field inference. The browser decompresses a bounded gzip bundle containing the same quantized polynomial controls or integer differences as the native codec, then reconstructs trajectories locally.

## Smooth playback and visibility

Stored-spline playback is the default for temporal codecs. It evaluates the encoded Bézier curves between baked times, including at 0.25× speed, without storing extra frames. Original birth times and visibility gaps remain intact.

Baked, overlay and error-comparison modes use audited original sample times. The position-error certificate covers those baked samples; it does not certify every intermediate time or derivative. Compression errors compare against the model's bake, independently of its fit to real scans.

## Measured performance

All original track identities, timestamps, visibility and organ labels are retained, covering all 236,045 visible samples.

| Quantity | Recorded value |
| --- | ---: |
| Dense float32 XYZ, byte visibility, timestamps and organ labels | 3,771,741 bytes |
| Selected browser trajectory bundle | 177,001 bytes |
| Dense-to-browser reduction | **21.31× smaller** |
| Fewer bytes than the tested dense-delta browser bundle | **26.7%** |
| Same selected method's native archive plus organ labels | 175,976 bytes |
| Maximum position error | 0.49999 source units |
| RMS position error | 0.26675 source units |
| Error budget | 0.5 source units |

The dataset describes its coordinate scale as consistent with millimetres; the qualified unit is **source units (~mm)**. Dense records include hidden coordinate slots. Bundle sizes include headers and metadata, but exclude application code, base64 overhead and the optional lossless comparison reference. Total HTML/download sizes are reported separately. The original neural checkpoint and seed representation form a separate storage baseline; these gains concern baked playback arrays.

The study measures eight native candidates, of which six export to the browser. The default viewer selects the smallest complete browser bundle. Temporal-only coding has a smaller native-only archive, so the browser and native objectives have different winners. This is a finite measured comparison on one bake.

## Evidence and figures

- [Study page](../../growfields-bake-study.html) and [full measurements](../../../trajectory_agent/web/growfields/report.json): candidate bytes, errors, timings, fingerprints and training provenance.
- [Browser interpolation audit](../../growfields-browser-interpolation-validation.json) and [independent bake replay audit](../../growfields-replay-audit.json).
- [README teaser](../../assets/readme-teaser.png), [vector version](../../assets/readme-teaser.svg), [figure evidence](../../assets/readme-teaser.json) and [rebuild script](../../../scripts/build_readme_teaser.py).

## Optional training and replay

The [training helper](../../../scripts/train_growfields_demo.py) and [bake-replay verifier](../../../scripts/verify_growfields_bake.py) accept explicit source, data and output paths. Run them in an environment satisfying the author's GrowFields requirements; the packaged viewer does not need that training environment.

The reduced run used one CPU, a 4 GiB address-space ceiling and about 518 MiB peak RSS. Its 5,000 steps took 66.31 seconds. Raw third-party scan files are not bundled.
