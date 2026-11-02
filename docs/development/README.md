# Development and reproduction

Read [AGENTS.md](../../AGENTS.md) before changing the project. Keep the decoded source-sample error and coverage contracts intact, count complete packets, and use explicit CPU, memory, workspace and time limits. Frozen reports are evidence; new algorithm measurements need new configurations and source identities.

## Tests

From the repository root:

```bash
python scripts/run_tests.py --memory-mib 2048 --cpu-seconds 240

node --max-old-space-size=256 tests/player.test.mjs
node --max-old-space-size=256 tests/browser-codec.test.mjs
node --max-old-space-size=256 tests/growfields-webgl.test.mjs
```

The Python runner applies process limits. Numerical work should use bounded batches and one worker by default. Candidate failures or exhausted budgets belong in the saved evidence; do not silently increase limits to obtain a preferred result.

## Build documentation and figures

```bash
python -m pip install -e '.[reports]'

python scripts/build_codec_guide.py --output-dir outputs/codec-guide
python scripts/build_readme_teaser.py --output-dir outputs/readme-teaser

python scripts/build_grouped_report.py \
  --evidence-dir docs/trajectory-grouped-benchmark \
  --checkout . --output-dir outputs
```

The [illustrated guide](../codec-guide/README.md) requires LaTeX (`latexmk` and `pdflatex`). Its figure builders use deterministic schematic examples and its measurement table uses the saved GrowFields study. The teaser builder also needs Node.js with `DecompressionStream` support; it decodes the packaged bundles and verifies their original-sample errors. The grouped-report builder renders frozen evidence without rerunning compression experiments. Install the report extra in addition to the normal project dependencies.

## Build the local/offline viewers

```bash
python scripts/build_player.py --output public --standalone trajectory-player.html
python scripts/build_growfields_demo.py --output public/growfields \
  --standalone growfields-comparison.html
python scripts/build_growfields_demo.py --output public/growfields-playback \
  --standalone growfields-playback.html --without-reference
```

See [trajectory visualization](../trajectory-player.md) for native archive decoding and portable previews, and [GrowFields](../demos/growfields/README.md) for bundle accounting and spline interpolation.

## CI configuration

The supplied [GitLab CI configuration](../../.gitlab-ci.yml) runs Python contracts and browser tests, then builds the static viewers as downloadable artifacts. The repository does not currently contain a GitHub Actions workflow; pushing to GitHub alone does not run the GitLab configuration there.

## Source provenance and agent use

This project extracts the trajectory codecs and selection workflow from Fit Outline. The legacy boundary fitter, sketch tools and website are outside its scope. [SOURCE_PROVENANCE.json](../../SOURCE_PROVENANCE.json) records the extraction and codec hashes.

The [encoder-selection guide](../encoder-selection.md) describes how to interpret pilots, final audits and saved decisions. A coding agent can follow the [selection skill](../../.agents/skills/choose-trajectory-encoder/SKILL.md); the Python selector remains deterministic, finite and independent of external language-model services.

[Documentation index](../README.md)
