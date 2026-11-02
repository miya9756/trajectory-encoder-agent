# Illustrated codec guide

The [technical note](codec-guide.pdf) explains the representations, temporal discrete optimization, decoded error contract and encoder-selection workflow. It includes a catalogue of all 31 public method names and the two extra dispatched research variants.

The PDF is intended for reading equations and explanations together. Standalone vector figures can be reused in the README, slides or a browser. Their examples are schematic; the GrowFields measurement table in the report uses saved full-bake evidence.

## Read or reuse

[PDF report](codec-guide.pdf) · [LaTeX source](codec-guide.tex) · [Method catalogue source](parts/method-catalogue.tex) · [Source fingerprints](build-manifest.json) · [Rendering and content checks](validation.json)

| Diagram | SVG |
| --- | --- |
| Field, visibility, error and packet accounting | [Input contract](figures/01-contract.svg) |
| Quantization, deltas, shuffling and field prediction | [Dense and predictive codecs](figures/02-predictive.svg) |
| Piecewise polynomials and finite shortest-path optimization | [Temporal sparsity](figures/03-temporal.svg) |
| Grouping control records and reversible layouts | [Grouping and ordering](figures/04-layouts.svg) |
| Anchors, affine fields, shared bases and rigid groups | [Shared spatial motion](figures/05-shared-motion.svg) |
| DCT, PCA and optional ZFP wrappers | [Transform codecs](figures/06-transforms.svg) |
| Why corrections use the serialized-and-decoded predictor | [Decoder-referenced residuals](figures/08-decoder-audit.svg) |
| Pilot measurement, byte selection and full-field publication | [Agent flowchart](figures/agent-selection-flow.svg) |

The agent measures every policy in the selected finite profile. Geometry descriptors change trial order, while complete packet bytes and fresh decoded audits determine eligibility and selection. A pilot recommendation and a verified complete-field archive are distinct results.

## Rebuild

From the project root, with the report dependencies and LaTeX installed:

```bash
python -m pip install -e '.[reports]'
python scripts/build_codec_guide.py --output-dir outputs/codec-guide
```

The builder uses one CPU, a 2 GiB address-space cap and explicit CPU/wall limits. It generates the PDF, reusable SVG/PDF figures, PNG previews and a source-fingerprint manifest. It runs no training or compression benchmarks. The documented implementation snapshot remains identified in the report and manifest.

[Selection policy details](../encoder-selection.md) · [Documentation index](../README.md)

The cloth-study update adds the `control-field` lattice predictor and distinguishes the separate [fixed-topology mesh workflow](../demos/cloth/README.md) from the generic trajectory selector. Source fingerprints identify the exact build.
