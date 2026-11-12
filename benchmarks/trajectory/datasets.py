"""Deterministic, numeric-only trajectory benchmark preparation.

No data are downloaded.  Real inputs remain under the user's local dataset roots;
only source identities and measurements belong in a redistributable report.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Iterator, Mapping

import numpy as np


DEFAULT_ROOTS = {
    "kubric": Path("/media/disk1/datasets/kubric/movi_f/ground_truth"),
    "adt": Path("/media/disk1/datasets/tapvid3d_dataset/adt"),
    "pstudio": Path("/media/disk1/datasets/tapvid3d_dataset/pstudio"),
    "drivetrack": Path("/media/disk1/datasets/tapvid3d_dataset/drivetrack"),
}
SOURCES = {
    "kubric": "https://huggingface.co/datasets/16lemoing/movi_f",
    "adt": "https://github.com/google-deepmind/tapnet/tree/main/tapnet/tapvid3d",
    "pstudio": "https://github.com/google-deepmind/tapnet/tree/main/tapnet/tapvid3d",
    "drivetrack": "https://github.com/google-deepmind/tapnet/tree/main/tapnet/tapvid3d",
}
SPLIT_RULE = (
    'sort ascending SHA256(UTF8(dataset+"/"+filename)); first 3 Kubric/1 each3D '
    'calibration; next6 Kubric/2 each3D heldout; next512 Kubric million scale '
    'disjoint all quality clips. No content-based selection.'
)


@dataclass
class Case:
    name: str
    X: np.ndarray
    times: np.ndarray
    valid: np.ndarray
    units: str
    tolerances: tuple[float, ...]
    dataset: str
    split: str
    metadata: dict = field(default_factory=dict)

    @property
    def positions(self) -> np.ndarray:
        return self.X


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_json(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def build_selection(roots: Mapping[str, Path] | None = None) -> dict:
    """Select by names only, never by compressibility, motion or visibility."""
    roots = DEFAULT_ROOTS if roots is None else roots
    selection = {}
    for dataset, root in roots.items():
        # Deliberately not rglob: local tmp/ subdirectories contain duplicates.
        suffix = "*.npy" if dataset == "kubric" else "*.npz"
        paths = sorted(
            Path(root).glob(suffix),
            key=lambda p: hashlib.sha256(f"{dataset}/{p.name}".encode()).hexdigest(),
        )
        ncal, nheld = (3, 6) if dataset == "kubric" else (1, 2)
        if len(paths) < ncal + nheld + (512 if dataset == "kubric" else 0):
            raise ValueError(f"Insufficient {dataset} input files under {root}")
        selection[dataset] = {
            "inventory_count": len(paths),
            "calibration": [p.name for p in paths[:ncal]],
            "heldout": [p.name for p in paths[ncal : ncal + nheld]],
            "million": [p.name for p in paths[ncal + nheld : ncal + nheld + 512]]
            if dataset == "kubric"
            else [],
        }
    return {"split_rule": SPLIT_RULE, "datasets": selection}


def freeze_selection(destination: Path, roots: Mapping[str, Path] | None = None) -> dict:
    """Create once, or verify the already frozen name-only selection."""
    selected = build_selection(roots)
    destination = Path(destination)
    if destination.exists():
        existing = json.loads(destination.read_text())
        if existing != selected:
            raise ValueError("Frozen selection differs; do not silently retune the split")
        return existing
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(selected, indent=2) + "\n")
    return selected


def _numeric_case(path: Path, dataset: str, split: str, *, hash_source: bool = True) -> Case:
    """Read only coordinate/visibility arrays; never unpickle image fields."""
    if dataset == "kubric":
        raw = np.load(path, allow_pickle=False)
        if raw.ndim != 3 or raw.shape[-1] != 3:
            raise ValueError(f"Unexpected Kubric layout: {path}: {raw.shape}")
        flags = raw[..., 2]
        if not np.all((flags == 0) | (flags == 1)):
            raise ValueError(f"Kubric visibility is not binary: {path}")
        source_X = raw[..., :2]
        visible = flags.astype(bool)
        units, tolerances = "pixels", (0.1, 0.5, 1.0)
        channel_contract = "input channels are x_pixels,y_pixels,visible; not XYZ"
    else:
        with np.load(path, allow_pickle=False) as archive:
            # Access only these keys. images_jpeg_bytes can be object arrays.
            source_X = np.asarray(archive["tracks_XYZ"]).transpose(1, 0, 2)
            source_visible = np.asarray(archive["visibility"])
        if source_X.ndim != 3 or source_X.shape[-1] != 3:
            raise ValueError(f"Unexpected TAPVid3D layout: {path}: {source_X.shape}")
        if source_visible.shape != source_X.shape[:2][::-1]:
            raise ValueError(f"Visibility/coordinate shape mismatch: {path}")
        if not np.all((source_visible == 0) | (source_visible == 1)):
            raise ValueError(f"TAPVid3D visibility is not binary: {path}")
        visible = source_visible.T.astype(bool, copy=False)
        units, tolerances = "meters", (0.001, 0.01, 0.05)
        channel_contract = "tracks_XYZ is camera-coordinate XYZ in meters; visibility separate"
    finite = np.all(np.isfinite(source_X), axis=-1)
    if np.any(visible & ~finite):
        raise ValueError(f"Visible source sample has nonfinite coordinates: {path}")
    X = np.ascontiguousarray(source_X, dtype=np.float32)
    if np.any(visible & ~np.all(np.isfinite(X), axis=-1)):
        raise ValueError(f"Float32 reference conversion overflow: {path}")
    valid = np.ascontiguousarray(visible)
    # Conversion is a benchmark-reference policy, separately quantified, not codec error.
    rounding = np.linalg.norm(source_X.astype(np.float64) - X.astype(np.float64), axis=-1)
    rounding_max = float(np.max(rounding[valid], initial=0))
    count_valid = int(valid.sum())
    metadata = {
        "source_filename": path.name,
        "source_path": str(path.resolve()),
        "source_uri": SOURCES[dataset],
        "source_sha256": sha256_file(path) if hash_source else None,
        "source_bytes": path.stat().st_size,
        "source_position_dtype": source_X.dtype.str,
        "source_shape_tracks_frames_dimensions": list(source_X.shape),
        "reference_dtype": "float32",
        "reference_conversion": "IEEE float32 nearest; codec error is against this explicit reference",
        "reference_rounding_max_visible_euclidean": rounding_max,
        "coordinate_contract": channel_contract,
        "time_units": "frame_index",
        "visibility_policy": "all source-visible coordinates retained; invisible coordinates not part of distortion contract",
        "tracks": int(X.shape[0]),
        "frames": int(X.shape[1]),
        "dimensions": int(X.shape[2]),
        "valid_samples": count_valid,
        "total_samples": int(valid.size),
        "valid_fraction": float(valid.mean()),
        "empty_tracks": int(np.sum(~valid.any(axis=1))),
        "invisible_finite_samples": int(np.sum(~visible & finite)),
        "nonfinite_invisible_samples": int(np.sum(~visible & ~finite)),
        "visible_mask_sha256": hashlib.sha256(np.ascontiguousarray(valid).tobytes()).hexdigest(),
        "reference_positions_sha256": hashlib.sha256(X.tobytes()).hexdigest(),
    }
    return Case(
        f"{dataset}-{path.stem}",
        X,
        np.arange(X.shape[1], dtype=np.float64),
        valid,
        units,
        tolerances,
        dataset,
        split,
        metadata,
    )


def save_case(case: Case, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "name": case.name,
        "units": case.units,
        "tolerances": case.tolerances,
        "dataset": case.dataset,
        "split": case.split,
        "metadata": case.metadata,
    }
    np.savez(
        destination,
        X=case.X,
        times=case.times,
        valid=case.valid,
        metadata=np.frombuffer(_canonical_json(meta), dtype=np.uint8),
    )


def read_case(path: Path) -> Case:
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(archive["metadata"].tobytes())
        result = Case(
            meta["name"],
            archive["X"],
            archive["times"],
            archive["valid"],
            meta["units"],
            tuple(meta["tolerances"]),
            meta["dataset"],
            meta["split"],
            meta["metadata"],
        )
    for key, actual in (
        (
            "reference_positions_sha256",
            hashlib.sha256(np.ascontiguousarray(result.X).tobytes()).hexdigest(),
        ),
        (
            "visible_mask_sha256",
            hashlib.sha256(np.ascontiguousarray(result.valid).tobytes()).hexdigest(),
        ),
    ):
        if key in result.metadata and result.metadata[key] != actual:
            raise ValueError(f"Prepared numeric data changed: {path}: {key}")
    return result


def load_cases(data_dir: Path | str, split: str = "heldout") -> Iterator[Case]:
    """Stream prepared quality cases without loading every dataset at once."""
    manifest = json.loads((Path(data_dir) / "manifest.json").read_text())
    for record in manifest["cases"]:
        if record["split"] == split:
            yield read_case(Path(data_dir) / record["prepared_file"])


def iter_million(
    data_dir: Path | str, roots: Mapping[str, Path] | None = None, verify_hash: bool = True
) -> Iterator[Case]:
    """512 distinct clips = 1,048,576 real tracks, streamed one clip at a time."""
    roots = DEFAULT_ROOTS if roots is None else roots
    manifest = json.loads((Path(data_dir) / "manifest.json").read_text())
    for record in manifest["million_scale"]["sources"]:
        path = Path(roots["kubric"]) / record["source_filename"]
        case = _numeric_case(path, "kubric", "million_scale", hash_source=verify_hash)
        if verify_hash and case.metadata["source_sha256"] != record["source_sha256"]:
            raise ValueError(f"Million-scale input changed: {path}")
        case.metadata["source_manifest_sha256"] = record["source_sha256"]
        case.metadata["source_hash_verified_this_load"] = bool(verify_hash)
        yield case


def prepare(
    data_dir: Path | str,
    roots: Mapping[str, Path] | None = None,
    *,
    include_million_hashes: bool = True,
) -> dict:
    roots = DEFAULT_ROOTS if roots is None else roots
    data_dir = Path(data_dir)
    selected = freeze_selection(data_dir / "selection-frozen.json", roots)
    records = []
    inventory = {}
    for dataset, root in roots.items():
        suffix = "*.npy" if dataset == "kubric" else "*.npz"
        names = sorted(p.name for p in Path(root).glob(suffix))
        inventory[dataset] = {
            "direct_file_count": len(names),
            "sorted_filenames_sha256": hashlib.sha256("\n".join(names).encode()).hexdigest(),
            "nested_directories_excluded": True,
        }
        for split in ("calibration", "heldout"):
            for filename in selected["datasets"][dataset][split]:
                case = _numeric_case(Path(root) / filename, dataset, split)
                prepared = Path(split) / f"{case.name}.npz"
                save_case(case, data_dir / prepared)
                records.append(
                    {
                        "name": case.name,
                        "dataset": dataset,
                        "split": split,
                        "units": case.units,
                        "tolerances": case.tolerances,
                        "prepared_file": str(prepared),
                        **case.metadata,
                    }
                )
    million_records = []
    if include_million_hashes:
        for filename in selected["datasets"]["kubric"]["million"]:
            path = Path(roots["kubric"]) / filename
            # mmap only the numeric header; file hashing reads all source bytes.
            a = np.load(path, mmap_mode="r", allow_pickle=False)
            if a.shape != (2048, 24, 3) or a.dtype != np.float32:
                raise ValueError(f"Unexpected million-scale shape/dtype: {path}")
            million_records.append(
                {
                    "source_filename": filename,
                    "source_sha256": sha256_file(path),
                    "source_bytes": path.stat().st_size,
                    "tracks": 2048,
                    "frames": 24,
                    "dimensions": 2,
                }
            )
    manifest = {
        "version": 1,
        "selection_frozen_sha256": sha256_file(data_dir / "selection-frozen.json"),
        "selection": selected,
        "inventory": inventory,
        "case_order": "dataset order kubric,adt,pstudio,drivetrack; within split filename-SHA rank",
        "reference_policy": "all tracks, all frames; float32 coordinates; source visibility preserved exactly; distortion only source-visible finite samples; frame-index times",
        "cases": records,
        "million_scale": {
            "dataset": "kubric",
            "source_uri": SOURCES["kubric"],
            "selection_disjoint_from_quality_clips": True,
            "clip_count": len(million_records),
            "tracks": sum(r["tracks"] for r in million_records),
            "sources": million_records,
        },
        "redistribution": "Do not distribute prepared real-case NPZ files; only code, identities, and aggregate results",
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def synthetic_cases(seed: int = 20261101, tracks: int = 64, frames: int = 96) -> Iterator[Case]:
    """Controlled stress cases, always separate from the real-data headline."""
    rng = np.random.default_rng(seed)
    times = np.r_[0.0, np.cumsum(rng.uniform(0.5, 1.5, frames - 1))]
    u = times / times[-1]
    t = u[None, :, None]
    origin = rng.uniform(-1, 1, (tracks, 1, 3))
    velocity = rng.normal(0, 0.4, (tracks, 1, 3))
    acceleration = rng.normal(0, 0.3, (tracks, 1, 3))
    jerk = rng.normal(0, 0.15, (tracks, 1, 3))
    phase = rng.uniform(0, 2 * np.pi, (tracks, 1, 3))
    stop_progress = np.minimum(t / 0.3, 1) + np.maximum((t - 0.65) / 0.35, 0)
    corner = origin + velocity * np.minimum(t, 0.5) + acceleration * np.maximum(t - 0.5, 0)
    coherent_motion = np.concatenate(
        (0.3 * np.sin(2 * np.pi * t), 0.2 * np.cos(2 * np.pi * t), 0.4 * t), axis=-1
    )
    values = {
        "stationary": np.broadcast_to(origin, (tracks, frames, 3)).copy(),
        "linear": origin + velocity * t,
        "quadratic": origin + velocity * t + acceleration * t * t,
        "cubic": origin + velocity * t + acceleration * t * t + jerk * t * t * t,
        "smooth_oscillation": origin + 0.15 * np.sin(2 * np.pi * t + phase) + velocity * t,
        "stops": origin + velocity * stop_progress,
        "corner": corner,
        "noisy_smooth": origin + velocity * t + 0.003 * rng.normal(size=(tracks, frames, 3)),
        "random_walk": origin + np.cumsum(rng.normal(0, 0.02, (tracks, frames, 3)), axis=1),
        "coherent_field": origin + coherent_motion + 0.001 * rng.normal(size=(tracks, frames, 3)),
        "visibility_gaps": origin + velocity * t + 0.1 * np.sin(4 * np.pi * t + phase),
    }
    for name, positions in values.items():
        valid = np.ones((tracks, frames), dtype=bool)
        if name == "visibility_gaps":
            valid[:, frames // 4 : frames // 2] = False
            valid[:, 3 * frames // 4 : 7 * frames // 8] = False
            valid[0] = False
            if tracks > 1:
                valid[1] = False
                valid[1, frames // 2] = True
        yield Case(
            f"synthetic-{name}",
            np.ascontiguousarray(positions, dtype=np.float32),
            times.copy(),
            valid,
            "units",
            (0.001, 0.01, 0.05),
            "synthetic",
            "synthetic",
            {
                "generator_seed": seed,
                "generator_case": name,
                "time_units": "irregular synthetic time",
                "not_real_data_headline": True,
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--skip-million-hashes", action="store_true")
    for dataset, default in DEFAULT_ROOTS.items():
        parser.add_argument(f"--{dataset}-root", type=Path, default=default)
    args = parser.parse_args()
    roots = {dataset: getattr(args, f"{dataset}_root") for dataset in DEFAULT_ROOTS}
    manifest = prepare(args.data_dir, roots, include_million_hashes=not args.skip_million_hashes)
    print(
        json.dumps(
            {
                "quality_cases": len(manifest["cases"]),
                "million_clips": manifest["million_scale"]["clip_count"],
                "million_tracks": manifest["million_scale"]["tracks"],
                "manifest": str(args.data_dir / "manifest.json"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
