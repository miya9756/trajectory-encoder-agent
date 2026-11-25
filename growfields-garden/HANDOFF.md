# GrowFields Garden — hand-off

A static page for [GrowFields](https://github.com/Joaquin-Gajardo/growfields) (ECCV 2026): the
eight test-split plants of the paper, each regrown with the public code, standing together on one
bed and growing from their first scan to their last. It is plain HTML and JavaScript with no build
step and no server side, so it can live anywhere a folder of files can.

## What is in this folder

| Path | What it is |
|---|---|
| `index.html` | The page: layout, styles and text. |
| `garden.js` | The scene. Two renderers over the same data: WebGPU when the browser has it, WebGL2 otherwise. |
| `data/garden.json` | One entry per plant: scan days, organs, bounding box, file name. |
| `data/*.bin.gz` | One packed point trajectory per plant (positions and normals for every frame). |
| `media/` | 4K stills, a 1080p video and square GIFs for slides. |
| `tools/grow_garden.sh` | Regrows `data/` from a GrowFields checkout. |
| `tools/export_garden.py` | Packs the dense-interpolation PLYs into `data/`. |

Only `index.html`, `garden.js` and `data/` are needed to serve the page.

## Putting it on your homepage

Every path in the page is relative, so the folder works at any depth.

**As a sub-page of your own site.** Copy the three items into the source of the site under a
folder of your choice, for example `garden/`. For a GitHub Pages homepage that source is the
repository behind `<your-name>.github.io`:

```bash
cp -r index.html garden.js data  <your-pages-source>/garden/
```

Commit and push; it is then live at `https://<your-name>.github.io/garden/`. Link to it with an
ordinary `<a href="garden/">`. The GrowFields project page
(`joaquin-gajardo.github.io/growfields`) can host it the same way.

**Inside another page.** The `?embed` switch drops the title block and keeps the scene, the
labels and the timeline, which is what you want in a frame:

```html
<iframe src="garden/?embed" title="GrowFields Garden" loading="lazy"
        style="width:100%;aspect-ratio:16/9;border:0;border-radius:12px"></iframe>
```

**To look at it locally.** It has to be served over HTTP, because the page fetches its data:

```bash
python3 -m http.server 8765 --directory .
```

Then open `http://localhost:8765`.

If GitHub Pages is built with Jekyll, nothing here needs excluding. If a host serves `.gz` files
with `Content-Encoding: gzip`, the page notices the data is already unpacked and carries on.

## Media for slides

| File | What it is |
|---|---|
| `media/growfields-garden-title-4k.png` | 3840×2160 still with the title and authors (Sergey Prokudin's name set large), no controls. |
| `media/growfields-garden-clean-4k.png` | The same view with no text at all. |
| `media/growfields-garden-1080p.mp4` | 14 s, 1920×1080, 30 fps, H.264: the whole bed growing while the camera orbits. |
| `media/growfields-four-species-square-720.gif` | 720×720 looping GIF, small title only: maize, sorghum, tobacco and tomato growing together. |
| `media/growfields-maize-square-720.gif` | 720×720 looping GIF of one maize plant growing, small title only. |
| `media/*-square-540.gif` | The same two at 540×540, for when file size matters. |
| `media/*-square-720.mp4` | The same frames as H.264, a fraction of the GIF's size. |

In Google Slides a GIF goes in with Insert → Image and loops by itself. A video has to be uploaded
to Google Drive first and inserted with Insert → Video; Drive plays it back at up to 1080p, which
is why the video is rendered at that size. All of these were captured from the page itself in
`?poster` mode, so they can be re-rendered at another moment, angle or size.

## Things you may want to change

- The dedication line at the bottom right ("for Sergey") is the `<p id="dedication">` element in
  `index.html`. Delete it for a neutral page. The author list keeps the paper's order; the name
  in bold is the `<b>` in `<p class="authors">`.
- Title, authors and link pills are plain HTML in `<header id="hero">`.
- Colours per species are the `SPECIES` table in `garden.js`; growth speed and the pause at the end
  are `GROW_SECONDS` and `HOLD_SECONDS`.
- URL switches: `?backend=webgl2` or `?backend=webgpu` forces a renderer (the badge at the top
  right does the same), `?u=0.8` opens paused at 80 % of the growth, `?embed` is described above,
  and `?poster` hides the controls for a screenshot (`?poster=title` keeps the title and
  authors, `?poster=name` only a small title; add `&solo=<sequence name>` to show one plant alone). `?only=<name>,<name>` keeps a chosen few
  plants and re-arranges the bed around them.

## How the plants were made

Each plant is one run of the released configuration `configs/per_organ/shared_continuous.yaml`
(the "Ours" row) at commit `3f8e947`, seed 42, with a single override: `default_model.n_steps`.
The exact command is in `tools/grow_garden.sh`; the values used are recorded in
`data/garden.json`.

- **Shorter schedule than the paper.** These runs use 9,000 steps; the paper uses 50,000. The
  plants are therefore under-trained relative to the published numbers and should not be read as
  reproducing them. `STEPS=50000 tools/grow_garden.sh` regrows the data on the paper's schedule
  (roughly 20 minutes per plant alone on an RTX A6000).
- **Frames between scan days** come from `scripts/generate_interpolation.py`, unmodified.
- **What the page adds on top of the model.** A leaf that emerges at scan *k* has no prediction
  before *k*, since the model integrates each organ from its first observed cloud. The page fades
  such a leaf in over the preceding interval by unfolding it from its attachment point. That
  unfolding is an animation, not a model output; from the leaf's first scan onward every position
  is the model's. Organs that stop being observed fade out the same way.
- Normals are the ones the interpolation script estimates; they are used only for shading.

## Before publishing

- **Data permission.** The first frame of every organ is its TrackPlant3D scan, and every later
  frame is derived from it. The GrowFields README says the processed dataset is redistributed with
  the permission of the TrackPlant3D and Pheno4D authors, and that the Conn et al. scans are
  CC BY 4.0. Whether showing these eight plants on a public page falls within that is for the
  paper's authors to confirm.
- **WebGPU.** The WebGL2 renderer was checked on screen. The WebGPU renderer was checked off
  screen: in Chrome with a software Vulkan adapter it compiles, builds its pipelines, and a frame
  rendered to a texture and read back shows the same scene as WebGL2 (`?backend=webgpu&debug=readback`
  repeats that check). The machine this was built on could not put a WebGPU canvas on screen, so
  the on-screen path on a real GPU has not been seen. If WebGPU reports any error at run time the
  page reloads itself onto WebGL2. Please open the page once in a WebGPU browser and click the
  badge at the top right to compare the two.
- **Browser support.** The data is unpacked with `DecompressionStream`, available in current
  Chrome, Edge, Firefox and Safari.
- **Fonts** are loaded from Google Fonts (Fraunces, JetBrains Mono) and fall back to system fonts
  if that request is blocked.
- **Size.** See the `bytes` field in `data/garden.json`; the plants stream in one at a time.

## Credits

Method, code and data: Joaquin Gajardo, Michele Volpi, Marko Mihajlovic, Siyu Tang, Lukas Roth and
Sergey Prokudin, *GrowFields: Compositional 4D Neural Fields for Topology-Changing Plant Growth*,
ECCV 2026. Dataset: TrackPlant3D (Li, Liu, Xu, Jin, 2024), built on Pheno4D and Conn et al.
This page only renders what that code produces.
