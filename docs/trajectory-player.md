# Trajectory visualization

[Documentation](README.md) · [GrowFields spline/WebGL demo](demos/growfields/README.md) · [Fixed-topology surface viewer](demos/cloth/README.md)

The player shows trajectory points and gap-aware trails at their original timestamps, with 2D pan, 3D orbit, zoom, time scrubbing and playback. It needs no images or depth maps. Use the native player for compressed `.trc` archives, or the separate [GrowFields demo](demos/growfields/README.md) for browser-side decoding and stored-spline slow-motion playback.

For cloth or other fully observed, fixed-topology mesh caches, the separate [mesh workflow](demos/cloth/README.md) retains triangle connectivity and provides a WebGL2 surface viewer with overlay and position-error views. Its `MVIEW001` offline comparison contains dense original/decoded display positions, not native compressed controls. Its linear frame interpolation, byte accounting and limits are documented there; it does not replace the gap-aware trajectory player.

## Open a native archive

```bash
python -m trajectory_agent.player serve --archive-dir /path/to/archives --port 8767
```

Open the printed localhost URL, then choose an archive or open one through the browser. The local server decodes one packet per request. Choose a packet to explore another track window; large fields do not need to be loaded into the browser at once.

Each loaded preview samples whole track rows uniformly when necessary, preserving stable IDs through time and leaving visibility gaps unconnected. The side panel distinguishes the full field, packet window, displayed subset, coverage and float32 display conversion. The codec's source-dtype sample-error contract precedes this visualization conversion. The player checks archive structure and reconstruction metadata; it has no original uncompressed reference with which to independently remeasure compression error.

## Resource bounds

The server is single-threaded and binds only `127.0.0.1`. Defaults are one core, 2 GiB hard address space, 256 MiB packet workspace, 60 seconds per request and 3,600 total process CPU seconds. It retains one bounded, seek-only native index with at most 100,000 packets.

The browser holds one preview, bounded to 1,024 tracks, 4,096 frames and 262,144 positions. It draws at most 32,768 trail segments at 30 fps and stops animating while paused. Portable previews have an 8 MiB file limit.

Directory listings are capped at 128 entries and report omitted files; use explicit file opening for another archive. The browser's upload limit is 256 MiB, while the server caps total upload disk use at 512 MiB. Larger native archives can be read from the archive directory. Closing the server cleans up its upload spool.

## Export a portable preview

```bash
python -m trajectory_agent.player export field.trc -o preview.tview \
  --packet 0 --max-tracks 512
```

`TVIEW001` is a portable, uncompressed visualization window: a bounded JSON header, original float64 timestamps, float32 positions, covered/source masks and retained-track flags. Original IDs, coverage statistics and measured display-cast error are in its header. The player reports this additional cast error when the source archive uses float64.

A `.tview` is separate from the compressed storage format and does not replace the complete field. Its exported size must not be counted as the native `.trc` archive size.

## Build a static player

```bash
python scripts/build_player.py --output public --standalone trajectory-player.html
```

Scripts, styles and the bundled synthetic demo are embedded, so the resulting HTML can open directly from disk without a Python server or remote dependencies. Open exported `.tview` files through its file button. Native `.trc` archives use the local Python decoder described above. No original third-party arrays are included in the synthetic demo.

The supplied [GitLab CI configuration](../.gitlab-ci.yml) runs Python contracts and browser parser tests and builds the static player as a downloadable artifact. Run the player browser tests locally with:

```bash
node --max-old-space-size=256 tests/player.test.mjs
```
