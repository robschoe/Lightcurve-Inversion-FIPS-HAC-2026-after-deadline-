"""Evaluate all relevant LightcurveSDFNet checkpoints on the validation shapes and the challenge objects.

The script lists every .pth file below --root without PyTorch (--list stops here), selects the
checkpoints of each run (best and last epoch, curated folders, KNOWN_PICKS, final_model.pth; copies
once, damaged files skipped) and evaluates them on --sets: hac410 (released challenge objects with the
official Blender curves and the true shapes) and val (fixed validation shapes with the training curves
of each run). Every reconstruction is scored with and without the convention step, with the project
measures and the official measures of the challenge. Finished evaluations are reused.

Usage:
    python scripts/evaluate_all_checkpoints.py --root checkpoints --list
    python scripts/evaluate_all_checkpoints.py --root checkpoints --hac-raw-dir data/HAC_data_May_8 --truth-dir data/hac_truth
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import multiprocessing
import os
import pickle
import re
import shutil
import sys
import tempfile
import time
import zipfile
from collections import OrderedDict, defaultdict
from concurrent.futures import BrokenExecutor, Future, ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

#Rules per run: pattern on the run name, group, training curves (old/new/?), default selection and
#description. The first match wins.
RUN_RULES = [
    (
        r"^final_model$",
        "abgabe",
        "old",
        "all",
        "Submission of 13 Sep (epoch 250, split of the old dataset)",
    ),
    (r"(?:^|_)\d+frames$", "frames", "old", "curated,picks", "Frame ablation, 1-180 frames"),
    (
        r"noresize(?:_\d+)?$|_resize$",
        "noresize",
        "old",
        "curated,picks",
        "Runs after the submission, 360 frames",
    ),
    (
        r"^(?:A_kontrolle|B_augment|B_final|C0_control|D_freq6)$",
        "abcd",
        "old",
        "best,last",
        "A, B, C0, D",
    ),
    (
        r"^B_augment2$",
        "abcd",
        "old",
        "best,last",
        "Recipe of B, new run from scratch (val old 0.81 / new 0.73)",
    ),
    (r"^DataFractionTest$", "datafraction", "?", "best,last", "Training on 1470 samples"),
    (
        r"^(?:F_blender|G_blender|H_cammix)(?:_seed\d+)?$",
        "blender",
        "new",
        "best,last",
        "newly rendered curves",
    ),
    (r"^H_fourier", "fourier", "new", "best,last", "Fourier decoder"),
    (r"latdim512", "latent512", "old", "none", "Latent 512"),
    (
        r"combined[_-]residual|residual",
        "entwicklung",
        "old",
        "none",
        "Development before the submission",
    ),
    (r".", "legacy", "-", "none", "early architectures, DiffusionNet"),
]
GROUP_ORDER = [
    "legacy",
    "entwicklung",
    "abgabe",
    "noresize",
    "latent512",
    "frames",
    "abcd",
    "datafraction",
    "blender",
    "fourier",
]
_P = "sdf_159k_net2_combined_residual_beta0_1_newsdf_freq8_sdf_"
#Epochs to evaluate when the curated folders are missing.
KNOWN_PICKS = {
    _P + k: (e,)
    for k, e in [
        ("5frames", 210),
        ("10frames", 280),
        ("20frames", 330),
        ("45frames", 370),
        ("90frames", 300),
        ("180frames", 200),
        ("noresize_4", 170),
        ("noresize_5", 210),
        ("noresize_6", 190),
        ("noresize_7", 160),
        ("noresize_8", 330),
        ("noresize_9", 380),
        ("resize", 290),
    ]
}
KIND_ORDER = {"best": 0, "epoch": 1, "final": 2, "other": 3}
METRICS = [
    ("voxel_score", True),
    ("side_view_similarity", True),
    ("boundary_distance_norm", False),
    ("shared_box_dice", True),
    ("shared_box_iou", True),
    ("official_projection", True),
    ("official_projection_theta0", True),
    ("official_voxel_m1", False),
    ("official_voxel_m2", False),
    ("rmax_over_R", None),
    ("half_height", None),
]
SAMPLE_COLUMNS = (
    ["sample", "status", "seconds", "radius", "frames_used"]
    + [m for m, _ in METRICS]
    + ["dice_score", "boundary_distance_px", "watertight", "voxels_gt", "voxels_recon"]
)

#1. Checkpoint metadata without PyTorch.
STORAGE_BYTES = dict(
    Float=4, Half=2, BFloat16=2, Double=8, Long=8, Int=4, Short=2, Char=1, Byte=1, Bool=1, Untyped=1
)
SAFE_BUILTINS = {
    "set",
    "frozenset",
    "slice",
    "range",
    "complex",
    "bytearray",
    "list",
    "dict",
    "tuple",
    "int",
    "float",
    "str",
    "bool",
    "object",
}


class _TensorRef:
    """Placeholder for a tensor of the checkpoint: storage key, size in bytes and shape."""

    def __init__(self, key, nbytes, shape):
        """Store the storage key, the size in bytes and the shape."""
        self.key, self.nbytes, self.shape = key, nbytes, tuple(int(s) for s in shape)


_Opaque = type(
    "_Opaque",
    (),
    {"__init__": lambda self, *a, **k: None, "__setstate__": lambda self, state: None},
)


class _MetadataUnpickler(pickle.Unpickler):
    """Unpickler that reads a checkpoint without PyTorch and without its tensor data."""

    def find_class(self, module, name):
        """Return stand-ins for tensors, storages and unknown classes."""

        if name.startswith("_rebuild_tensor"):
            return lambda storage, offset, size, *a: _TensorRef(storage[0], storage[1], size)
        if name.startswith("_rebuild_parameter"):
            return lambda data, *a: data
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        if module.startswith("torch") and name.endswith("Storage"):
            return name
        if (
            module.startswith("numpy")
            or (module == "builtins" and name in SAFE_BUILTINS)
            or (module, name) in {("copyreg", "_reconstructor"), ("_codecs", "encode")}
        ):
            return super().find_class(module, name)
        return type(name, (_Opaque,), {"__module__": module})

    def persistent_load(self, pid):
        """Return the storage key and its size in bytes instead of the storage."""
        return str(pid[2]), int(pid[4]) * STORAGE_BYTES.get(str(pid[1])[:-7], 4)


def _collect_tensors(obj, out, depth=0):
    """Collect all tensor placeholders of a nested checkpoint object."""

    if isinstance(obj, _TensorRef):
        out.append(obj)
    elif depth < 10 and (
        isinstance(obj, dict)
        or isinstance(obj, (list, tuple))
        and not (len(obj) > 1000 and isinstance(obj[0], int))
    ):
        for value in (obj.values() if isinstance(obj, dict) else obj):
            _collect_tensors(value, out, depth + 1)
    return out


def read_checkpoint_metadata(path):
    """Read parameter shapes, a fingerprint and the scalar entries of a checkpoint without PyTorch."""

    #Raises BadZipFile for truncated files.
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        pkl = next(n for n in names if n.endswith("data.pkl"))
        prefix = pkl[: -len("data.pkl")]
        obj = _MetadataUnpickler(io.BytesIO(archive.read(pkl))).load()
        sizes = {
            i.filename[len(prefix) + 5 :]: i.file_size
            for i in archive.infolist()
            if i.filename.startswith(prefix + "data/")
        }
        storages = {t.key: t.nbytes for t in _collect_tensors(obj, [])}
        if any(sizes.get(k) != n for k, n in storages.items()):
            raise ValueError("tensor data missing or of the wrong size (damaged file)")
        meta_obj = obj if isinstance(obj, dict) else {}
        state = meta_obj.get(
            "model_state_dict",
            meta_obj if all(isinstance(v, _TensorRef) for v in meta_obj.values()) else None,
        )
        if not isinstance(state, dict) or not state:
            raise ValueError("no model_state_dict in the checkpoint")
        state = OrderedDict(
            (re.sub(r"^(?:_orig_mod\.|module\.)+", "", k), v)
            for k, v in state.items()
            if isinstance(v, _TensorRef)
        )
        digest, tensors = hashlib.sha1(), list(state.values())
        for tensor in tensors[:1] + tensors[-1:]:
            with archive.open(prefix + "data/" + tensor.key) as handle:
                digest.update(handle.read(min(tensor.nbytes, 1 << 20)))
    meta = {}
    for key, value in meta_obj.items():
        value = value.item() if isinstance(value, np.generic) else value
        if key.endswith("state_dict"):
            continue
        if isinstance(value, (bool, int, float, str)) or value is None:
            meta[key] = value
        elif key.endswith("_indices") and isinstance(value, (list, tuple, np.ndarray)):
            meta[key[:-8] + "_size"] = len(value)
            meta[key[:-8] + "_sha1"] = hashlib.sha1(
                ",".join(str(int(i)) for i in value).encode()
            ).hexdigest()[:10]
    return {
        "shapes": {k: list(t.shape) for k, t in state.items()},
        "fingerprint": digest.hexdigest()[:12],
        "meta": meta,
    }


#2. Inventory, architecture and selection.
UnsupportedArchitecture = type("UnsupportedArchitecture", (Exception,), {})


def parse_file_name(path):
    """Return the run name and the kind (best, epoch, final, other) of a checkpoint file."""

    stem = path.stem
    if stem.startswith("best_by_voxel_score_"):
        return stem[len("best_by_voxel_score_") :], "best"
    match = re.match(r"^checkpoint\d+(?:_(.+))?$", stem)
    if match:
        run = match.group(1)
        return (path.parent.name if run in (None, "sdf") else run), "epoch"
    return stem, "final" if stem == "final_model" or stem.endswith("_final") else "other"


def short_run(run):
    """Shorten the long run names of the development phase."""

    run = run.replace(_P, "").replace(
        "sdf_159k_net2_combined_residual_beta0_1_newsdf_freq8_", "159k_freq8_"
    )
    return run.replace("_net2_combined_residual_beta0_1", "_res").replace("#", "n")


def classify_run(run, domain_overrides):
    """Return group, training curves, default selection and description of a run."""
    for pattern, group, domain, select, description in RUN_RULES:
        if re.search(pattern, run):
            for override, new_domain in domain_overrides:
                domain = new_domain if re.fullmatch(override, run) else domain
            return group, domain, select, description


def infer_architecture(shapes, meta, run=""):
    """Read the architecture of a checkpoint from its parameter shapes."""

    #A KeyError means an older version of the architecture.
    shape = shapes.__getitem__
    if "encoder.input_projection.0.weight" not in shapes:
        top = sorted({k.split(".")[1] for k in shapes if k.startswith("encoder.")})
        raise UnsupportedArchitecture(f"old architecture (encoder {'/'.join(top)})")
    hidden, in_channels, input_kernel = shape("encoder.input_projection.0.weight")
    feat = shape("encoder.feature_projection.0.weight")[0]
    fc_hidden, flat = shape("encoder.latent_projection.1.weight")
    latent = shape("encoder.latent_projection.4.weight")[0]
    blocks = sorted(
        int(m.group(1))
        for k in shapes
        for m in [re.match(r"encoder\.temporal_blocks\.(\d+)\.conv1\.weight$", k)]
        if m
    )
    num_modalities = int(meta.get("num_modalities") or (2 if in_channels % 2 == 0 else 1))
    if blocks != list(range(len(blocks))) or in_channels % num_modalities or flat % feat:
        raise UnsupportedArchitecture("unexpected encoder sizes")
    #Dilations are not stored; models for few frames keep the first blocks (1, 2, 4, ...).
    arch = {
        "num_modalities": num_modalities,
        "num_cameras": in_channels // num_modalities,
        "hidden": hidden,
        "input_kernel": input_kernel,
        "dilations": [2**i for i in range(len(blocks))],
        "feat": feat,
        "block_kernel": (
            shape("encoder.temporal_blocks.0.conv1.weight")[2] if blocks else input_kernel
        ),
        "pool": flat // feat,
        "fc_hidden": fc_hidden,
        "latent": latent,
        "num_freqs": 0,
        "fourier": None,
    }
    if "decoder.fc1.weight" in shapes and "decoder.film1.weight" not in shapes:
        in_dim = shape("decoder.fc1.weight")[1]
        num_freqs, remainder = divmod(in_dim - latent - 4, 6)
        if remainder or shape("decoder.fc3.weight")[1] != shape("decoder.fc2.weight")[0] + in_dim:
            raise UnsupportedArchitecture("unexpected decoder sizes")
        arch.update(
            decoder="mlp",
            num_freqs=num_freqs,
            mlp=[shape(f"decoder.fc{i}.weight")[0] for i in range(1, 5)],
        )
    elif "decoder.head.2.weight" in shapes:
        n = round(shape("decoder.head.2.weight")[0] ** (1 / 3))
        arch.update(
            decoder="fourier",
            fourier={
                "K": (n - 1) // 2,
                "L": float(meta.get("fourier_L", 1.25)),
                "grid": shape("decoder.basis")[0],
                "hidden": shape("decoder.head.0.weight")[0],
                "out_act": str(meta.get("fourier_out_act", "none")),
            },
        )
    else:
        raise UnsupportedArchitecture("decoder not supported")
    return arch


class Entry:
    """One checkpoint file with its metadata, architecture and selection state."""

    def __init__(self, path, root, info, error, args):
        """Read run, kind, epoch, group and architecture of a checkpoint."""

        self.path, self.rel = path, path.relative_to(root).as_posix()
        self.run, self.kind = parse_file_name(path)
        self.group, self.domain, self.default_select, self.description = classify_run(
            self.run, args.domain_overrides
        )
        self.curated = (
            path.parent != root and path.parent.relative_to(root).parts[0] in args.curated
        )
        self.info, self.error, self.arch, self.arch_error = info or {}, error, None, None
        self.meta = self.info.get("meta", {})
        match = re.match(r"^checkpoint(\d+)", path.stem)
        self.epoch = self.meta.get("epoch", int(match.group(1)) if match else None)
        match = re.search(r"(\d+)frames", self.run)
        self.frames = next(
            (int(self.meta[k]) for k in ("num_frames", "n_frames", "frames") if self.meta.get(k)),
            int(match.group(1)) if match else None,
        )
        if info:
            try:
                self.arch = infer_architecture(info["shapes"], self.meta, self.run)
            except (UnsupportedArchitecture, KeyError) as exc:
                self.arch_error = (
                    f"older version ({exc} missing)" if isinstance(exc, KeyError) else str(exc)
                )
        self.selected, self.status, self.duplicate_of, self.checkpoint_id = False, "", "", ""

    def sort_key(self):
        """Sort by group, run, epoch and kind."""
        return (
            GROUP_ORDER.index(self.group),
            self.run,
            -1 if self.epoch is None else self.epoch,
            KIND_ORDER[self.kind],
            self.rel,
        )

    def make_id(self):
        """Return a short identifier of run, kind and epoch, such as run__best400."""

        tag = {"best": "best", "epoch": "ep", "final": "final"}.get(self.kind, "x")
        return re.sub(
            r"[^A-Za-z0-9_.-]+",
            "_",
            f"{short_run(self.run)}__{tag}{'' if self.epoch is None else self.epoch}",
        )

    def inventory_row(self):
        """Return the row of this checkpoint for inventory.csv."""

        arch, meta = self.arch or {}, self.meta
        return {
            "path": self.rel,
            "group": self.group,
            "run": self.run,
            "kind": self.kind,
            "epoch": self.epoch,
            "status": self.status,
            "checkpoint_id": self.checkpoint_id,
            "duplicate_of": self.duplicate_of,
            "lc_domain": self.domain,
            "decoder": arch.get("decoder", ""),
            "frames": self.frames or "",
            "temporal_blocks": len(arch.get("dilations", [])),
            "num_freqs": arch.get("num_freqs", ""),
            "latent_dim": arch.get("latent", ""),
            "best_voxel_score": meta.get("best_voxel_score", ""),
            "train_size": meta.get("train_size", ""),
            "val_size": meta.get("val_size", ""),
            "fingerprint": self.info.get("fingerprint", ""),
            "note": "; ".join(filter(None, (self.error, self.arch_error))),
        }


def build_inventory(root, args, log):
    """Read the metadata of every .pth file below root."""

    paths = sorted(p for p in root.rglob("*.pth") if p.is_file())
    log(f"Inventory: {len(paths)} .pth files below {root}")
    entries = []
    for path in paths:
        try:
            info, error = read_checkpoint_metadata(path), None
        except Exception as exc:
            #Errors are reported per file.
            info, error = None, f"{type(exc).__name__}: {exc}"
        entries.append(Entry(path, root, info, error, args))
    return entries


def select_entries(entries, args):
    """Mark the checkpoints to evaluate: groups, default selection, picks and copies."""

    groups = (
        set(GROUP_ORDER)
        if args.groups == ["all"]
        else set(
            args.groups
            or [
                g
                for g in GROUP_ORDER
                if any(e.group == g and e.default_select != "none" for e in entries)
            ]
        )
    )
    if groups - set(GROUP_ORDER):
        raise SystemExit(
            f"--groups: unknown {sorted(groups - set(GROUP_ORDER))}; known: {GROUP_ORDER}"
        )
    by_run = defaultdict(list)
    for entry in entries:
        by_run[entry.run].append(entry)
    for run, files in by_run.items():
        default = files[0].default_select
        tokens = (args.select or (default if default != "none" else "last")).split(",")
        last = max(
            (e.epoch for e in files if e.kind == "epoch" and e.epoch is not None), default=None
        )
        for entry in files:
            entry.selected = (
                bool(re.search(args.only, entry.rel))
                if args.only
                else files[0].group in groups
                and (
                    "all" in tokens
                    or entry.curated
                    or ("best" in tokens and entry.kind == "best")
                    or ("final" in tokens and entry.kind == "final")
                    or (
                        "picks" in tokens
                        and entry.kind == "epoch"
                        and entry.epoch in KNOWN_PICKS.get(run, ())
                    )
                    or ("last" in tokens and entry.kind == "epoch" and entry.epoch == last)
                )
            )
            entry.status = "selected" if entry.selected else "not selected"
    keep = {}
    for entry in sorted(entries, key=lambda e: (e.curated, KIND_ORDER[e.kind], len(e.rel), e.rel)):
        if entry.selected and (entry.error or entry.arch is None):
            entry.selected = False
            entry.status = "UNREADABLE/TRUNCATED" if entry.error else "architecture not supported"
        elif entry.selected:
            #Evaluate copies of the same weights only once.
            key = (entry.info["fingerprint"], entry.epoch)
            if key in keep:
                entry.selected, entry.status, entry.duplicate_of = False, "copy", keep[key].rel
            keep.setdefault(key, entry)
    seen = set()
    for entry in sorted(entries, key=lambda e: (not e.selected, e.sort_key())):
        entry.checkpoint_id = entry.make_id()
        if entry.checkpoint_id in seen:
            entry.checkpoint_id += "_" + entry.info.get("fingerprint", "x")[:6]
        seen.add(entry.checkpoint_id)
    selected = sorted((e for e in entries if e.selected), key=Entry.sort_key)
    return selected[: args.max_checkpoints] if args.max_checkpoints else selected


def print_inventory(entries, log):
    """Print all checkpoints with their selection state."""

    log("\nOverview (+ evaluated, - copy, ! not evaluable)")
    for e in sorted(entries, key=Entry.sort_key):
        if e.selected or e.status not in ("not selected", ""):
            mark = "+" if e.selected else "-" if e.status == "copy" else "!"
            log(
                f"  {mark} [{e.group}] {e.rel:<80} Ep. {e.epoch!s:>5}  curves {e.domain}  {e.status}"
                + (
                    f" = {e.duplicate_of}"
                    if e.duplicate_of
                    else f" ({e.error or e.arch_error})" if e.error or e.arch_error else ""
                )
            )


def write_csv(path, rows, columns):
    """Write rows to a CSV file, with the given columns first."""

    path.parent.mkdir(parents=True, exist_ok=True)
    extra = sorted({k for row in rows for k in row} - set(columns))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns) + extra, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: (
                        ("" if not np.isfinite(v) else f"{v:.6g}")
                        if isinstance(v, float)
                        else "" if v is None else v
                    )
                    for k, v in row.items()
                }
            )


#3. Lightcurves and samples.
def resolve_path(text):
    """Resolve a path relative to the working directory or to the project root."""

    path = Path(text).expanduser()
    return (
        path.resolve() if path.is_absolute() or path.exists() else (PROJECT_ROOT / path).resolve()
    )


def load_lightcurve(path):
    """Load one lightcurve CSV as in lightcurve_fips.data.lightcurves: 21 channels, each divided by its mean."""

    values = np.loadtxt(path, delimiter=",", dtype=np.float32, ndmin=2)[:, 1:]
    if values.shape[1] != 28:
        raise ValueError(f"28 camera columns expected, got {values.shape[1]}")
    values = values[:, [4 * d + k for d in range(7) for k in (0, 2, 3)]]
    return values / (values.mean(axis=0, keepdims=True) + 1e-8)


def sample_key(folder):
    """Return batch/sample of a sample folder."""
    return "/".join([p for p in re.split(r"[\\/]+", str(folder)) if p][-2:])


class CsvSource:
    """Lightcurves read from the CSV files of each sample."""

    def __init__(self, label, globs=("lc_bin*.csv", "lc_intens*.csv")):
        """Store the label, the loader and the file patterns."""
        self.label, self.loader, self.globs = label, load_lightcurve, globs

    def files(self, folder):
        """Return the binary and the intensity CSV of a sample folder."""

        bins, intens = (sorted(folder.glob(g)) for g in self.globs)
        if not bins or not intens:
            raise FileNotFoundError(f"{' or '.join(self.globs)} missing in {folder}")
        return bins[0], intens[0]

    def load(self, folder):
        """Load both lightcurves of a sample with shape (2, 21, frames)."""
        return (
            np.stack([self.loader(f) for f in self.files(folder)], axis=0)
            .transpose(0, 2, 1)
            .astype(np.float32)
        )


class CacheSource:
    """Lightcurves read from a cache file of build_lc_cache.py."""

    def __init__(self, label, path, index_folders):
        """Open the cache, detect its layout and map the samples to their rows."""

        self.label, self.path = label, path
        self.array = np.load(path, mmap_mode="r")
        s = self.array.shape
        self.layout = (
            "N,2,21,T"
            if len(s) == 4 and s[1:3] == (2, 21)
            else (
                "N,2,T,21"
                if len(s) == 4 and s[1] == 2 and s[3] == 21
                else "N,42,T" if len(s) == 3 and s[1] == 42 else None
            )
        )
        if self.layout is None or s[0] != len(index_folders):
            raise SystemExit(
                f"{path}: shape {s} does not match the {len(index_folders)} samples of the dataset index."
            )
        self.row = {sample_key(f): i for i, f in enumerate(index_folders)}

    def load(self, folder):
        """Load both lightcurves of a sample with shape (2, 21, frames)."""

        if sample_key(folder) not in self.row:
            raise KeyError(f"{sample_key(folder)} is not in the index of {self.path.name}")
        lc = np.asarray(self.array[self.row[sample_key(folder)]], dtype=np.float32)
        lc = lc.transpose(0, 2, 1) if self.layout == "N,2,T,21" else lc.reshape(2, 21, -1)
        return np.ascontiguousarray(lc)


def reduce_frames(lc, n_frames):
    """Keep n_frames evenly spaced frames, as for the models trained on fewer frames."""

    total = lc.shape[-1]
    if not n_frames or n_frames >= total:
        return lc, total
    return (
        np.ascontiguousarray(lc[..., np.floor(np.arange(n_frames) * total / n_frames).astype(int)]),
        n_frames,
    )


def find_ground_truth_stl(folder):
    """Return the original asteroid*.stl of a sample folder, or None."""

    candidates = sorted(
        p
        for p in folder.glob("asteroid*.stl")
        if not any(t in p.stem for t in ("_reconstruct", "_repaired", "_temporary", "_enforce"))
    )
    return candidates[0] if candidates else None


def parse_radius(*paths):
    """Read the radius from the first file name that contains radius<value>."""

    match = next(
        filter(None, (re.search(r"radius([0-9]+(?:\.[0-9]+)?)", Path(p).name) for p in paths)), None
    )
    if match is None:
        raise ValueError("no 'radius<value>' in the STL or lightcurve file name")
    return float(match.group(1))


def dataset_index(data_root, n_points, cache_file, log):
    """Return the sample folders in the order of the training index, cached in cache_file."""

    if not cache_file.exists():
        log(f"Indexing {data_root} as in training, this takes a few minutes ...")
        from lightcurve_fips.data.datasets import AsteroidSDFPointDatasetCombined

        with contextlib.redirect_stdout(io.StringIO()):
            samples = AsteroidSDFPointDatasetCombined(str(data_root), n_points=n_points).samples
        cache_file.write_text("\n".join(str(s["folder"]) for s in samples) + "\n", encoding="utf-8")
    folders = [
        Path(line) for line in cache_file.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    log(f"  Dataset index: {len(folders)} samples")
    return folders


class EvalSet:
    """One evaluation set: sample folders, SDF resolution, lightcurve source, true shapes and radii."""

    def __init__(self, name, folders, sdf_res, lc_mode, source, truth=None, radii=None):
        """Store the folders, the settings, the true shapes and the radii of the set."""

        self.name, self.folders, self.sdf_res, self.lc_mode, self.source = (
            name,
            folders,
            sdf_res,
            lc_mode,
            source,
        )
        #Per folder; otherwise asteroid*.stl and radius<R> in the file names.
        self.truth, self.radii = truth or {}, radii or {}
        self.list_hash = hashlib.sha1(
            "\n".join(sample_key(f) for f in folders).encode()
        ).hexdigest()[:10]


def read_sample_list(path, data_root):
    """Read a list of sample folders, one batch/sample per line."""

    folders = []
    for line in (l.strip() for l in path.read_text(encoding="utf-8").splitlines()):
        if line and not line.startswith("#"):
            folder = Path(line)
            if not folder.exists() and data_root is not None:
                folder = data_root.joinpath(*sample_key(line).split("/"))
            folders.append(folder)
    return folders


#4. Network, rebuilt with the parameter names of the project code.
_T = {}


def torch_parts():
    """Import PyTorch and define the network modules once."""

    if _T:
        return _T
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def positional_encoding(points, num_freqs):
        """Return the points with sine and cosine of them at num_freqs frequencies."""
        return torch.cat(
            [points]
            + [
                f(2.0**i * torch.pi * points)
                for i in range(num_freqs)
                for f in (torch.sin, torch.cos)
            ],
            dim=-1,
        )

    def axis_basis(t, K, L):
        """Return the Fourier basis along one axis: 1 and cosine and sine of the first K frequencies."""

        arg = torch.pi / L * t[..., None] * torch.arange(1, K + 1, device=t.device, dtype=t.dtype)
        return torch.cat([torch.ones_like(t)[..., None], torch.cos(arg), torch.sin(arg)], -1)

    def conv(c_in, c_out, k, d=1):
        """Return a circular 1D convolution without bias."""
        return nn.Conv1d(
            c_in,
            c_out,
            k,
            dilation=d,
            padding=(k - 1) * d // 2,
            padding_mode="circular",
            bias=False,
        )

    class CircularResidualBlock(nn.Module):
        """Residual block of two circular convolutions with group normalization."""

        def __init__(self, channels, kernel_size, dilation):
            """Create the convolutions, normalizations and the activation."""

            super().__init__()
            self.conv1, self.norm1 = conv(channels, channels, kernel_size, dilation), nn.GroupNorm(
                8, channels
            )
            self.conv2, self.norm2 = conv(channels, channels, kernel_size, dilation), nn.GroupNorm(
                8, channels
            )
            self.act = nn.SiLU()

        def forward(self, x):
            """Apply the block with its skip connection."""
            return self.act(self.norm2(self.conv2(self.act(self.norm1(self.conv1(x))))) + x)

    class Encoder(nn.Module):
        """Lightcurve encoder with the parameter names of the project code."""

        def __init__(self, a):
            """Create the input projection, the residual blocks and the latent head."""

            super().__init__()
            self.input_projection = nn.Sequential(
                conv(a["num_modalities"] * a["num_cameras"], a["hidden"], a["input_kernel"]),
                nn.GroupNorm(8, a["hidden"]),
                nn.SiLU(),
            )
            self.temporal_blocks = nn.Sequential(
                *[CircularResidualBlock(a["hidden"], a["block_kernel"], d) for d in a["dilations"]]
            )
            self.feature_projection = nn.Sequential(
                nn.Conv1d(a["hidden"], a["feat"], 1, bias=False),
                nn.GroupNorm(8, a["feat"]),
                nn.SiLU(),
            )
            self.pool = nn.AdaptiveAvgPool1d(a["pool"])
            self.latent_projection = nn.Sequential(
                nn.Flatten(),
                nn.Linear(a["feat"] * a["pool"], a["fc_hidden"]),
                nn.SiLU(),
                nn.Dropout(0.05),
                nn.Linear(a["fc_hidden"], a["latent"]),
            )

        def forward(self, lc):
            """Encode the lightcurves of a batch into latent codes."""

            b, m, c, t = lc.shape
            x = self.temporal_blocks(self.input_projection(lc.reshape(b, m * c, t)))
            return self.latent_projection(self.pool(self.feature_projection(x)))

    class MLPDecoder(nn.Module):
        """SDF decoder with the parameter names of SDFDecoder2."""

        def __init__(self, a):
            """Create the layers of the decoder."""

            super().__init__()
            self.num_freqs, in_dim, (h1, h2, h3, h4) = (
                a["num_freqs"],
                a["latent"] + 4 + 6 * a["num_freqs"],
                a["mlp"],
            )
            self.fc1, self.fc2, self.fc3 = (
                nn.Linear(in_dim, h1),
                nn.Linear(h1, h2),
                nn.Linear(h2 + in_dim, h3),
            )
            self.fc4, self.out, self.act = nn.Linear(h3, h4), nn.Linear(h4, 1), nn.SiLU()

        def forward(self, latent, points, radius):
            """Predict the SDF at the query points."""

            b, n, _ = points.shape
            x0 = torch.cat(
                [
                    latent[:, None, :].expand(-1, n, -1),
                    positional_encoding(points, self.num_freqs),
                    radius.view(b)[:, None, None].expand(-1, n, 1),
                ],
                dim=-1,
            )
            h = torch.cat([self.act(self.fc2(self.act(self.fc1(x0)))), x0], dim=-1)
            return self.out(self.act(self.fc4(self.act(self.fc3(h))))).squeeze(-1)

    class FourierDecoder(nn.Module):
        """Predict the Fourier coefficients of the truncated SDF on the periodic box [-L, L)^3."""

        def __init__(self, latent_dim, K, L, grid, hidden, out_act="none"):
            """Create the coefficient head and the scaling of the coefficients."""

            super().__init__()
            n = 2 * K + 1
            self.K, self.L, self.grid, self.use_tanh = K, L, grid, out_act == "tanh"
            self.register_buffer("scale", torch.ones(n, n, n))
            self.head = nn.Sequential(
                nn.Linear(latent_dim + 1, hidden), nn.SiLU(), nn.Linear(hidden, n**3)
            )
            self.register_buffer("basis", axis_basis(torch.linspace(-L, L, grid + 1)[:-1], K, L))

        def coefficients(self, latent, radius):
            """Return the Fourier coefficients for a batch of latent codes and radii."""

            n = 2 * self.K + 1
            return (
                self.head(torch.cat([latent, radius.reshape(-1, 1).to(latent.dtype)], -1)).view(
                    -1, n, n, n
                )
                * self.scale
            )

        def grid_values(self, c, B):
            """Evaluate the Fourier series on the grid given by the axis basis B."""
            return torch.einsum(
                "nayz,xa->nxyz",
                torch.einsum("nabz,yb->nayz", torch.einsum("nabc,zc->nabz", c, B), B),
                B,
            )

        def forward(self, latent, points, radius):
            """Evaluate the series on the training grid and interpolate it trilinearly at the points."""

            with torch.autocast(device_type=latent.device.type, enabled=False):
                c = self.coefficients(latent.float(), radius.float())
                vol = self.grid_values(c, self.basis).permute(0, 3, 2, 1)[:, None]
                u = (points.float() + self.L) * self.grid / (2 * self.L) * 2 / (self.grid - 1) - 1
                out = F.grid_sample(
                    vol,
                    u[:, :, None, None, :],
                    mode="bilinear",
                    padding_mode="border",
                    align_corners=True,
                ).view(points.shape[0], -1)
            return torch.tanh(out) if self.use_tanh else out

        def reconstruct(self, latent, radius, resolution, bound):
            """Evaluate the exact series on the reconstruction grid."""

            t = torch.linspace(-bound, bound, resolution, device=latent.device)
            v = self.grid_values(
                self.coefficients(latent.float(), radius.float()), axis_basis(t, self.K, self.L)
            )
            return torch.tanh(v) if self.use_tanh else v

    class Net(nn.Module):
        """Encoder and decoder as in LightcurveSDFNet."""

        def __init__(self, a):
            """Create the encoder and the decoder of the given architecture."""

            super().__init__()
            self.encoder = Encoder(a)
            self.decoder = (
                FourierDecoder(a["latent"], **a["fourier"])
                if a["decoder"] == "fourier"
                else MLPDecoder(a)
            )

    _T.update(torch=torch, Net=Net)
    return _T


def prepare_model(entry, args, device, log):
    """Build the network of a checkpoint and load its weights."""

    T = torch_parts()
    torch = T["torch"]
    try:
        checkpoint = torch.load(entry.path, map_location="cpu", weights_only=True)
    except Exception:
        #Older PyTorch versions or extra objects in the checkpoint.
        checkpoint = torch.load(entry.path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model_state_dict", checkpoint)
    model = T["Net"](entry.arch)
    model.load_state_dict(
        {re.sub(r"^(?:_orig_mod\.|module\.)+", "", k): v for k, v in state.items()}, strict=True
    )
    model.to(device).eval()
    return model


def predict_sdf_grid(model, arch, lc, radius_norm, res, extent, chunk, device, fourier_exact):
    """Predict the SDF on linspace(-extent, extent, res)^3, indexed [x, y, z] as in reconstruct_sdf."""

    torch = torch_parts()["torch"]
    with torch.inference_mode():
        lc_t = torch.from_numpy(np.ascontiguousarray(lc[None], dtype=np.float32)).to(device)
        radius = torch.tensor([radius_norm], dtype=torch.float32, device=device)
        latent = model.encoder(lc_t)
        if arch["decoder"] == "fourier" and fourier_exact:
            return model.decoder.reconstruct(latent, radius, res, extent)[0].float().cpu().numpy()
        coords = torch.linspace(-extent, extent, res, device=device, dtype=torch.float32)
        points = torch.stack(torch.meshgrid(coords, coords, coords, indexing="ij"), dim=-1).reshape(
            -1, 3
        )
        values = [
            model.decoder(latent, points[s : s + chunk][None], radius).reshape(-1).float().cpu()
            for s in range(0, len(points), chunk)
        ]
        return torch.cat(values).reshape(res, res, res).numpy()


#5. Measures, computed in worker processes.
def enforce_coordinate_convention(mesh, radius):
    """Scale a mesh to z from -1 to 1 and a largest distance from the z-axis of radius."""

    import trimesh

    mesh, v = mesh.copy(), mesh.vertices.copy()
    v[:, :2] *= radius / np.linalg.norm(v[:, :2], axis=1).max()
    v[:, 2] = (v[:, 2] - 0.5 * (v[:, 2].min() + v[:, 2].max())) * 2.0 / np.ptp(v[:, 2])
    mesh.vertices = v
    trimesh.repair.fix_normals(mesh, multibody=True)
    return mesh


#Official projection measure, a port of twoDmetric.m (HAC_data_May_8/Evaluation_measures): center
#each mesh on the mean of its vertices, rotate it about z by theta and project it onto the x-y plane,
#rasterize all triangles into 500 x 500 px in the frame of the true shape (5 % margin), fill holes,
#keep the largest component, trace the outer boundary and resample it at 1000 points by arc length.
#The score is max(0, 1 - RMS of the nearest distances in both directions / diagonal).


def _rasterize_triangles(x, y, faces, size):
    """Rasterize all triangles like poly2mask: pixel (r, c) is set if (c + 1, r + 1) lies inside one."""

    mask = np.zeros((size, size), dtype=bool)
    tx, ty = x[faces] - 1.0, y[faces] - 1.0
    area = (tx[:, 1] - tx[:, 0]) * (ty[:, 2] - ty[:, 0]) - (tx[:, 2] - tx[:, 0]) * (
        ty[:, 1] - ty[:, 0]
    )
    c0, c1 = np.maximum(np.ceil(tx.min(1)), 0).astype(int), np.minimum(
        np.floor(tx.max(1)), size - 1
    ).astype(int)
    r0, r1 = np.maximum(np.ceil(ty.min(1)), 0).astype(int), np.minimum(
        np.floor(ty.max(1)), size - 1
    ).astype(int)
    keep = (np.abs(area) > 1e-12) & (c1 >= c0) & (r1 >= r0)
    tx, ty, c0, c1, r0, r1 = tx[keep], ty[keep], c0[keep], c1[keep], r0[keep], r1[keep]
    extent, lower = np.maximum(c1 - c0, r1 - r0) + 1, 0
    for k in (2, 4, 8, 16, 32, 64, 128, 256, size):
        group, lower = np.nonzero((extent > lower) & (extent <= k))[0], k
        off_r, off_c = (a.ravel() for a in np.meshgrid(np.arange(k), np.arange(k), indexing="ij"))
        step = max(1, 4_000_000 // (k * k))
        for start in range(0, len(group), step):
            g = group[start : start + step]
            rr, cc = r0[g, None] + off_r, c0[g, None] + off_c
            (ax, bx, qx), (ay, by, qy) = (tx[g, i, None] for i in range(3)), (
                ty[g, i, None] for i in range(3)
            )
            e1 = (bx - ax) * (rr - ay) - (by - ay) * (cc - ax)
            e2 = (qx - bx) * (rr - by) - (qy - by) * (cc - bx)
            e3 = (ax - qx) * (rr - qy) - (ay - qy) * (cc - qx)
            inside = ((e1 >= -1e-9) & (e2 >= -1e-9) & (e3 >= -1e-9)) | (
                (e1 <= 1e-9) & (e2 <= 1e-9) & (e3 <= 1e-9)
            )
            hit = (rr <= r1[g, None]) & (cc <= c1[g, None]) & inside
            mask[rr[hit], cc[hit]] = True
    return mask


def _trace_outer_boundary(mask):
    """Trace the closed outer boundary of a mask like bwboundaries as (x, y) points, None if empty."""

    padded = np.pad(mask, 1)
    found = np.argwhere(padded.T)
    if not len(found):
        return None
    start = (int(found[0][1]), int(found[0][0]))
    dirs = [(0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1)]
    boundary, p, back, first_next = [start], start, (start[0], start[1] - 1), None
    for _ in range(8 * padded.size):
        k = dirs.index((back[0] - p[0], back[1] - p[1]))
        for i in range(1, 9):
            q = (p[0] + dirs[(k + i) % 8][0], p[1] + dirs[(k + i) % 8][1])
            if padded[q]:
                back = (p[0] + dirs[(k + i - 1) % 8][0], p[1] + dirs[(k + i - 1) % 8][1])
                break
        else:
            return np.array([[start[1] - 1, start[0] - 1]] * 2, dtype=float)
        if p == start and first_next is not None and q == first_next:
            break
        first_next = q if first_next is None else first_next
        p = q
        boundary.append(p)
    return (np.array(boundary, dtype=float) - 1.0)[:, ::-1]


def _resample_by_arclength(curve, n):
    """Resample a curve at n points evenly spaced in arc length."""

    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))])
    s_new = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(s_new, s, curve[:, 0]), np.interp(s_new, s, curve[:, 1])], axis=1)


def _rotate_xy(vertices, theta):
    """Rotate the vertices about z by theta degrees and return their x and y coordinates."""

    t = np.deg2rad(theta)
    return vertices[:, :2] @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]).T


def _projection_boundary(vertices, faces, theta, frame, img_size, n_points):
    """Return the resampled outer boundary of the top view of a mesh."""

    from scipy import ndimage

    proj = _rotate_xy(vertices, theta)
    x = (proj[:, 0] - frame[0]) / frame[2] * (img_size - 1) + 1
    y = (proj[:, 1] - frame[1]) / frame[2] * (img_size - 1) + 1
    mask = ndimage.binary_fill_holes(_rasterize_triangles(x, y, faces, img_size))
    labels, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    if n > 1:
        mask = labels == (np.argmax(np.bincount(labels.ravel())[1:]) + 1)
    boundary = _trace_outer_boundary(mask)
    return None if boundary is None else _resample_by_arclength(boundary, n_points)


def official_projection_score(
    true_mesh, recon_mesh, theta=0.0, img_size=500, n_points=1000, cache=None
):
    """Return the side-view score of twoDmetric.m in [0, 1], 1 for identical top views."""

    from scipy.spatial import cKDTree

    v_gt = np.asarray(true_mesh.vertices, dtype=float) - np.asarray(
        true_mesh.vertices, dtype=float
    ).mean(axis=0)
    v_rec = np.asarray(recon_mesh.vertices, dtype=float) - np.asarray(
        recon_mesh.vertices, dtype=float
    ).mean(axis=0)
    cache = {} if cache is None else cache
    if ("gt", theta) not in cache:
        proj = _rotate_xy(v_gt, theta)
        lo, hi = proj.min(axis=0), proj.max(axis=0)
        diag = float(np.hypot(*(hi - lo)))
        lo, hi = lo - 0.05 * diag, hi + 0.05 * diag
        frame = (lo[0], lo[1], float(max(hi - lo)))
        cache[("gt", theta)] = (
            frame,
            diag,
            _projection_boundary(v_gt, true_mesh.faces, theta, frame, img_size, n_points),
        )
    frame, diag, gt_points = cache[("gt", theta)]
    rec_points = _projection_boundary(v_rec, recon_mesh.faces, theta, frame, img_size, n_points)
    if rec_points is None:
        return float("nan")
    d = np.concatenate(
        [cKDTree(gt_points).query(rec_points)[0], cKDTree(rec_points).query(gt_points)[0]]
    )
    return float(max(0.0, 1.0 - np.sqrt(np.mean(d**2)) / (diag / frame[2] * (img_size - 1))))


def parse_thetas(text):
    """Parse rotation angles given as start:stop:step or as a comma-separated list."""

    if ":" in text:
        a, b, c = (float(v) for v in text.split(":"))
        return [float(v) for v in np.arange(a, c + b / 2, b)]
    return [float(v) for v in text.split(",") if v.strip()]


def score_reconstruction(
    true_stl, recon_stl, radius, conventions, voxel_res, proj_res, rvd_pitch, thetas=(0.0,)
):
    """Score a reconstruction against the true shape for each convention."""

    import trimesh
    from lightcurve_fips.evaluation.evaluate import (
        compare_stl_files,
        make_watertight_with_pymeshfix,
        relative_volume_difference_voxelized,
    )

    results, cache, true_mesh = {}, {}, trimesh.load(true_stl, force="mesh")
    for convention in conventions:
        row = {}
        try:
            path = Path(recon_stl)
            if convention == "enforce":
                stretched = path.with_name(path.stem + "_enforce.stl")
                enforce_coordinate_convention(trimesh.load(path, force="mesh"), radius).export(
                    stretched
                )
                path = stretched
            row["watertight"] = bool(trimesh.load(path, force="mesh").is_watertight)
            if not row["watertight"]:
                with contextlib.redirect_stdout(io.StringIO()):
                    make_watertight_with_pymeshfix(
                        path, path.with_name(path.stem + "_repaired.stl")
                    )
                path = path.with_name(path.stem + "_repaired.stl")
            vox, side = compare_stl_files(
                true_stl,
                path,
                voxel_resolution=voxel_res,
                projection_resolution=proj_res,
                per_axis_normalization=False,
            )
            row.update(
                {
                    "voxel_score": float(vox["voxel_score"]),
                    "dice_score": float(vox["dice_score"]),
                    "voxels_gt": int(vox["count_A"]),
                    "voxels_recon": int(vox["count_B"]),
                    "side_view_similarity": float(side["mean_boundary_similarity"]),
                    "boundary_distance_norm": float(side["mean_boundary_distance_normalized"]),
                    "boundary_distance_px": float(side["mean_boundary_distance_px"]),
                }
            )
            #Official voxel measure, files read by meshio as in metrics.py.
            if rvd_pitch > 0:
                m1, m2 = relative_volume_difference_voxelized(
                    str(true_stl), str(path), pitch=rvd_pitch
                )
                row.update(
                    official_voxel_m1=float(m1),
                    official_voxel_m2=float(m2),
                    shared_box_dice=1.0 - float(m2),
                    shared_box_iou=1.0 - float(m1),
                )
            if thetas:
                recon_mesh = trimesh.load(path, force="mesh")
                scores = [
                    official_projection_score(true_mesh, recon_mesh, t, cache=cache) for t in thetas
                ]
                row.update(
                    official_projection=float(np.nanmean(scores)),
                    official_projection_theta0=float(scores[0]),
                )
            row["status"] = "ok"
        except Exception as exc:
            #One failed measure must not stop the run.
            row["status"] = f"failed: {type(exc).__name__}: {exc}"
        results[convention] = row
    return results


#6. Evaluation.
def summarize(rows):
    """Return mean, median, standard deviation and worst tenth of every measure."""

    ok = [r for r in rows if r.get("status") == "ok"]
    summary = {"n_samples": len(rows), "n_ok": len(ok), "n_failed": len(rows) - len(ok)}
    for metric, higher in METRICS:
        v = np.array(
            [r[metric] for r in ok if isinstance(r.get(metric), (int, float))], dtype=float
        )
        v = v[np.isfinite(v)]
        if v.size:
            summary[metric] = {
                "mean": float(v.mean()),
                "median": float(np.median(v)),
                "std": float(v.std()),
                "n": int(v.size),
                "worst_10pct": (
                    None if higher is None else float(np.percentile(v, 10 if higher else 90))
                ),
            }
    #Failed reconstructions counted as 0.
    for metric in ("voxel_score", "shared_box_dice"):
        v = [
            (
                float(r[metric])
                if r.get("status") == "ok"
                and isinstance(r.get(metric), (int, float))
                and np.isfinite(r[metric])
                else 0.0
            )
            for r in rows
        ]
        summary[f"{metric}_mean_failures_as_0"] = float(np.mean(v)) if v else float("nan")
    return summary


def stat(summary, metric, key="mean"):
    """Return one statistic of one measure from a summary, NaN if it is missing."""

    value = summary.get(metric, {})
    value = value.get(key) if isinstance(value, dict) else None
    return float("nan") if value is None else value


def fmt(value, digits=3):
    """Format a number for the console, '-' if it is missing."""
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) and np.isfinite(value) else "-"


def lightcurve_source(eval_set, entry, ctx):
    """Return the lightcurve source and its label for a checkpoint on an evaluation set."""

    if eval_set.lc_mode == "released":
        return ctx["released"], "offiziell"
    if entry.domain == "new":
        return ctx["csv"], "csv (new, eigene)"
    if entry.domain == "old" and ctx["old"] is not None:
        return ctx["old"], "alt (Cache) (eigene)"
    if entry.domain == "old":
        return ctx["csv"], "csv (new) STATT alt"
    return ctx["csv"], "csv (new), Trainingskurven unbekannt"


def evaluate_on_set(entry, model, eval_set, source, args, device, pool, run_dirs, log):
    """Reconstruct and score all samples of a set with one checkpoint."""

    from lightcurve_fips.training.utils import sdf_to_stl

    conventions, rows = args.conventions, {c: {} for c in args.conventions}
    mesh_dir = (
        run_dirs[conventions[0]] / "meshes"
        if args.keep_meshes
        else Path(tempfile.mkdtemp(prefix="lc_eval_"))
    )
    mesh_dir.mkdir(parents=True, exist_ok=True)
    r_max = args.r_max or float(entry.meta.get("R_max") or 6.0)
    pending, total, started = [], len(eval_set.folders), time.perf_counter()

    def collect(folder, base, future, t0):
        """Store the scores of one finished sample."""

        try:
            scored = future.result()
        except BrokenExecutor:
            raise
        except Exception as exc:
            scored = {c: {"status": f"failed: {type(exc).__name__}: {exc}"} for c in conventions}
        for c in conventions:
            rows[c][str(folder)] = {
                "sample": str(folder),
                **base,
                **scored[c],
                "seconds": round(time.perf_counter() - t0, 2),
            }
        done, first = len(rows[conventions[0]]), rows[conventions[0]][str(folder)]
        text = (
            f"voxel {fmt(first.get('voxel_score'))}  box-dice {fmt(first.get('shared_box_dice'))}  official: "
            f"Voxel 1-Dice {fmt(first.get('official_voxel_m2'))}  projection {fmt(first.get('official_projection'))}"
            if first.get("status") == "ok"
            else first.get("status", "")[:90]
        )
        if (
            args.verbose
            or done == total
            or done % max(1, total // 10) == 0
            or first.get("status") != "ok"
        ):
            eta = (time.perf_counter() - started) / done * (total - done) / 60
            log(
                f"    [{done:4d}/{total}] {sample_key(folder):<28} {text}  (remaining ~{eta:.0f} min)"
            )

    try:
        for folder in eval_set.folders:
            t0, base = time.perf_counter(), {}
            try:
                true_stl = eval_set.truth.get(folder) or find_ground_truth_stl(folder)
                if true_stl is None:
                    raise FileNotFoundError("asteroid*.stl missing")
                lc, frames_used = reduce_frames(source.load(folder), entry.frames)
                radius = eval_set.radii.get(folder) or parse_radius(
                    true_stl, *getattr(source, "files", lambda f: [])(folder)
                )
                base = {"radius": radius, "frames_used": frames_used}
                sdf = predict_sdf_grid(
                    model,
                    entry.arch,
                    lc,
                    radius / r_max,
                    eval_set.sdf_res,
                    args.grid_extent,
                    args.chunk,
                    device,
                    args.fourier_eval == "exact",
                )
                recon = mesh_dir / f"{sample_key(folder).replace('/', '_')}__{eval_set.name}.stl"
                with contextlib.redirect_stdout(io.StringIO()) as captured:
                    mesh = sdf_to_stl(sdf, recon, radius=radius, grid_extent=args.grid_extent)
                if mesh is None:
                    raise RuntimeError(
                        "no surface ("
                        + (captured.getvalue().strip()[:120] or "SDF without zero crossing")
                        + ")"
                    )
                base.update(
                    rmax_over_R=float(np.linalg.norm(mesh.vertices[:, :2], axis=1).max() / radius),
                    half_height=float(np.ptp(mesh.vertices[:, 2]) / 2.0),
                )
                job = (
                    score_reconstruction,
                    str(true_stl),
                    str(recon),
                    radius,
                    conventions,
                    args.voxel_res,
                    args.proj_res,
                    args.rvd_pitch,
                    args.thetas,
                )
                pending.append((folder, base, pool.submit(*job), t0))
            except BrokenExecutor:
                raise
            except Exception as exc:
                #A failed sample is counted, not fatal.
                pending.append((folder, base, Future(), t0))
                pending[-1][2].set_exception(exc)
            while pending and (pending[0][2].done() or len(pending) > 4 * max(1, args.workers)):
                collect(*pending.pop(0))
        while pending:
            collect(*pending.pop(0))
    finally:
        if not args.keep_meshes:
            shutil.rmtree(mesh_dir, ignore_errors=True)
    return {
        c: [rows[c][str(f)] for f in eval_set.folders if str(f) in rows[c]] for c in conventions
    }


def settings_signature(entry, eval_set, convention, source_label, args):
    """Return a hash of all settings, used to reuse finished evaluations."""

    values = {
        "fingerprint": entry.info.get("fingerprint"),
        "epoch": entry.epoch,
        "set": eval_set.name,
        "list": eval_set.list_hash,
        "lc": source_label,
        "frames": entry.frames,
        "convention": convention,
        "sdf_res": eval_set.sdf_res,
        "extent": args.grid_extent,
        "voxel_res": args.voxel_res,
        "proj_res": args.proj_res,
        "rvd_pitch": args.rvd_pitch,
        "fourier": args.fourier_eval,
        "r_max": args.r_max,
        "official": [2, args.thetas],
    }
    return hashlib.sha1(json.dumps(values, sort_keys=True, default=str).encode()).hexdigest()[:12]


def summary_line(entry, eval_set, convention, source_label, summary, run_dir, minutes):
    """Return the line of one evaluation for summary_all.csv."""

    line = {
        "set": eval_set.name,
        "convention": convention,
        "checkpoint_id": entry.checkpoint_id,
        "group": entry.group,
        "run": entry.run,
        "kind": entry.kind,
        "epoch": entry.epoch,
        "decoder": entry.arch["decoder"],
        "frames": entry.frames or "",
        "lc_domain": entry.domain,
        "lc_source": source_label,
        **{k: summary[k] for k in ("n_samples", "n_ok", "n_failed")},
    }
    for column, metric, key in [
        ("voxel_mean", "voxel_score", "mean"),
        ("voxel_median", "voxel_score", "median"),
        ("voxel_worst10", "voxel_score", "worst_10pct"),
        ("side_view_mean", "side_view_similarity", "mean"),
        ("boundary_distance_mean", "boundary_distance_norm", "mean"),
        ("box_dice_mean", "shared_box_dice", "mean"),
        ("box_dice_median", "shared_box_dice", "median"),
        ("box_dice_worst10", "shared_box_dice", "worst_10pct"),
        ("box_iou_mean", "shared_box_iou", "mean"),
    ] + [
        (f"{m}_mean", m, "mean")
        for m in (
            "official_voxel_m1",
            "official_voxel_m2",
            "official_projection",
            "official_projection_theta0",
            "rmax_over_R",
            "half_height",
        )
    ]:
        line[column] = stat(summary, metric, key)
    return {
        **line,
        "voxel_mean_failures_as_0": summary.get("voxel_score_mean_failures_as_0", float("nan")),
        "box_dice_mean_failures_as_0": summary.get(
            "shared_box_dice_mean_failures_as_0", float("nan")
        ),
        "train_best_voxel_score": entry.meta.get("best_voxel_score", ""),
        "minutes": round(minutes, 1),
        "results_dir": str(run_dir),
        "checkpoint_path": str(entry.path),
    }


#7. Main program.
def parse_args():
    """Parse the command-line arguments."""

    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add = p.add_argument
    for name, default in [
        ("--root", "checkpoints"),
        ("--sample-list", "evaluation_results/checkpoint59_C0_control/" "samples.txt"),
        ("--hac-raw-dir", "data/HAC_data_May_8"),
        ("--truth-dir", "data/hac_truth"),
        ("--hac-objects", "4-10"),
        ("--data-root", "data/dataset"),
        ("--output-dir", "evaluation_results/all_checkpoints"),
        ("--device", None),
    ]:
        add(name, default=default)
    for name, kind, default in [
        ("--max-checkpoints", int, 0),
        ("--num-samples", int, 0),
        ("--n-points", int, 8192),
        ("--sdf-res", int, 64),
        ("--hac-sdf-res", int, 256),
        ("--grid-extent", float, 1.1),
        ("--chunk", int, 200_000),
        ("--voxel-res", int, 128),
        ("--proj-res", int, 128),
    ]:
        add(name, type=kind, default=default)
    for name in ("--keep-meshes", "--force", "--verbose"):
        add(name, action="store_true")
    add("--only", help="Regex on the path: evaluate exactly these files (any group, any epoch).")
    add("--list", action="store_true", help="Inventory and selection only, no evaluation.")
    add(
        "--groups",
        nargs="+",
        help=f"Groups to evaluate ('all'; default: all with a default selection): {GROUP_ORDER}.",
    )
    add(
        "--select",
        help="Selection per run for all groups: comma list of best, last, final, picks, all.",
    )
    add(
        "--curated",
        nargs="*",
        default=["eval", "eval2", "framecheckpoints"],
        help="Folders always taken.",
    )
    add(
        "--domain",
        nargs="*",
        default=[],
        metavar="RUN=old|new",
        help="Training curves of a run (regex).",
    )
    add("--sets", nargs="+", default=["hac410"], choices=["hac410", "val"])
    add(
        "--old-lc-cache",
        default="auto",
        help="Cache of the old curves (auto: data/lc_cache_alt.npy; none).",
    )
    add(
        "--allow-cross-domain",
        action="store_true",
        help="Without old curves, use the current ones (marked).",
    )
    add("--conventions", nargs="+", default=["raw", "enforce"], choices=["raw", "enforce"])
    add(
        "--rvd-pitch",
        type=float,
        default=0.02,
        help="Pitch of the official voxel measure (0 = skip).",
    )
    add(
        "--official-thetas",
        default="0:30:360",
        help="Angles of twoDmetric.m (range or list; none = skip).",
    )
    add(
        "--r-max",
        type=float,
        help="Radius normalization (default: R_max of the checkpoint, else 6).",
    )
    add("--fourier-eval", choices=["exact", "interp"], default="exact")
    add("--workers", type=int, help="Processes for the metrics (default: CPUs - 2; 0 = none).")
    args = p.parse_args()
    if args.workers is None:
        cpus = (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else (os.cpu_count() or 1)
        )
        args.workers = max(1, cpus - 2)
    if any("=" not in d or d.split("=", 1)[1] not in ("old", "new") for d in args.domain):
        raise SystemExit("--domain: expected RUN=old or RUN=new")
    args.domain_overrides, args.curated = [tuple(d.split("=", 1)) for d in args.domain], set(
        args.curated
    )
    args.thetas = [] if args.official_thetas == "none" else parse_thetas(args.official_thetas)
    return args


HAC_RADII = {
    1: 1.12,
    2: 1.42,
    3: 0.88,
    4: 1.475,
    5: 1.22,
    6: 0.925,
    7: 1.205,
    8: 1.24,
    9: 0.67,
    10: 3.95,
}


def challenge_frame(stl, radius, cache_dir, log=print):
    """Return the true shape in the challenge frame, rescaled into cache_dir if it is given in other units."""

    import trimesh

    mesh = trimesh.load(stl, force="mesh")
    (z0, z1), note = mesh.bounds[:, 2], "unchanged"
    if max(abs(z0 + 1), abs(z1 - 1)) > 0.01:
        mesh.apply_translation([0.0, 0.0, -(z0 + z1) / 2])
        mesh.apply_scale(2.0 / (z1 - z0))
        cache_dir.mkdir(parents=True, exist_ok=True)
        stl, note = (
            cache_dir / Path(stl).name,
            f"factor {2 / (z1 - z0):.5g} -> {cache_dir / Path(stl).name}",
        )
        mesh.export(stl)
    r = np.linalg.norm(mesh.vertices[:, :2], axis=1).max() / radius
    log(
        f"  {Path(stl).name}: z {z0:+.3f} to {z1:+.3f}, {note}, r_max/R {r:.3f}"
        + (
            ""
            if abs(r - 1) < 0.02
            else "  WARNING: r_max/R does not match R, check the position of the axis"
        )
    )
    return Path(stl)


def released_objects(args, log, cache_dir):
    """Return the challenge objects with released true shapes and their official curves."""

    a, _, b = args.hac_objects.partition("-")
    raw, truth_dir, truth, radii = (
        resolve_path(args.hac_raw_dir),
        resolve_path(args.truth_dir),
        {},
        {},
    )
    for x in range(int(a), int(b or a) + 1):
        folder, stl = (
            next(iter(sorted(raw.glob(f"AsteroidModel{x:02d}_shape_*"))), None),
            truth_dir / f"object{x}.stl",
        )
        if folder is None or not stl.exists():
            raise SystemExit(
                f"Object {x}: {stl if folder else raw / f'AsteroidModel{x:02d}_shape_*'} is missing."
            )
        truth[folder], radii[folder] = (
            challenge_frame(stl, HAC_RADII[x], cache_dir, log),
            HAC_RADII[x],
        )
    return EvalSet(
        "hac410",
        list(truth),
        args.hac_sdf_res,
        "released",
        f"HAC {args.hac_objects}, {truth_dir}",
        truth,
        radii,
    )


def setup_sets(args, selected, output_dir, log):
    """Create the evaluation sets and the lightcurve sources."""

    data_root = resolve_path(args.data_root)
    data_root = data_root if data_root.is_dir() else None
    ctx, sets = {
        "csv": CsvSource("csv"),
        "old": None,
        "released": CsvSource(
            "official", ("*/Asteroid*_binary_blender.txt", "*/Asteroid*_intensity_blender.txt")
        ),
    }, []
    if "val" in args.sets:
        list_path = resolve_path(args.sample_list)
        folders = read_sample_list(list_path, data_root)[: args.num_samples or None]
        missing = [f for f in folders if not f.is_dir()]
        if missing:
            raise SystemExit(
                f"{len(missing)} validation folders are missing, e.g. {missing[0]} (check --data-root)."
            )
        sets.append(EvalSet("val", folders, args.sdf_res, "own", f"List {list_path}"))
    if "hac410" in args.sets:
        sets.append(released_objects(args, log, output_dir / "truth_challenge_frame"))
    old_runs = sorted({short_run(e.run) for e in selected if e.domain == "old"})
    old_path = resolve_path(
        "data/lc_cache_alt.npy" if args.old_lc_cache == "auto" else args.old_lc_cache
    )
    if "val" in args.sets and old_runs and args.old_lc_cache != "none" and old_path.exists():
        log(f"Old curves: {old_path}")
        if data_root is None:
            raise SystemExit(
                f"--data-root {args.data_root} is missing (needed for the row order of the cache)."
            )
        order = dataset_index(data_root, args.n_points, output_dir / "dataset_index.txt", log)
        ctx["old"] = CacheSource("old (cache)", old_path, order)
        probe, check = sets[0].folders[:5], resolve_path("data/lc_cache.npy")
        #The current cache must match the csv files row by row.
        if check.exists() and check != old_path:
            worst = max(
                float(np.abs(CacheSource("", check, order).load(f) - ctx["csv"].load(f)).max())
                for f in probe
            )
            if worst > 1e-3:
                raise SystemExit(
                    f"{check} deviates by {worst:.3g} from the csv files: the row order does not match."
                )
            log(
                f"Row order of the caches checked with {check.name} (max. deviation from csv {worst:.1e})."
            )
        means = [float(ctx["old"].load(f).mean()) for f in probe]
        if any(abs(m - 1.0) > 0.05 for m in means):
            raise SystemExit(
                f"Old curves are not normalized per camera (mean {means}); check the cache."
            )
    elif "val" in args.sets and old_runs and not args.allow_cross_domain:
        raise SystemExit(
            f"No old curves ({old_path}) for {', '.join(old_runs)}. Give --old-lc-cache, "
            "or use the new curves on purpose: --allow-cross-domain or --sets hac."
        )
    elif "val" in args.sets and old_runs:
        log(
            "WARNING: runs on old curves are evaluated in 'val' with the current curves (lc_source)."
        )
    for s in sets:
        log(
            f"Set {s.name}: {len(s.folders)} shapes ({s.source}), SDF {s.sdf_res}^3, list {s.list_hash}"
        )
    return sets, ctx


def main():
    """Evaluate the selected checkpoints on all sets."""

    args = parse_args()
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / f"log_{datetime.now():%Y%m%d_%H%M%S}.txt"

    def log(text=""):
        """Print a line and append it to the log file."""

        print(text, flush=True)
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(text + "\n")

    root = resolve_path(args.root)
    if not root.is_dir():
        raise SystemExit(f"Checkpoint folder not found: {root}")
    entries = build_inventory(root, args, log)
    selected = select_entries(entries, args)
    print_inventory(entries, log)
    rows = [e.inventory_row() for e in sorted(entries, key=Entry.sort_key)]
    write_csv(output_dir / "inventory.csv", rows, list(rows[0]) if rows else [])
    bad = sum(e.status.startswith("UNREADABLE") for e in entries)
    log(
        f"\n{len(selected)} checkpoints selected, {bad} selected files unreadable or truncated. "
        f"Inventory: {output_dir / 'inventory.csv'}"
    )
    if args.list:
        return
    if not selected:
        raise SystemExit("Nothing to evaluate.")
    sets, ctx = setup_sets(args, selected, output_dir, log)
    import torch

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    #Keep this process's threads; workers get one BLAS thread each.
    torch.set_num_threads(torch.get_num_threads())
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    #With --workers 0, the measures run in a thread of this process.
    new_pool = lambda: (
        ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn"))
        if args.workers
        else ThreadPoolExecutor(1)
    )
    pool = new_pool()
    log(
        f"Device {device}, {args.workers} processes for the scoring, conventions {', '.join(args.conventions)}"
    )
    lines = []
    try:
        for number, entry in enumerate(selected, 1):
            log(
                "\n"
                + "=" * 110
                + f"\n[{number}/{len(selected)}] {entry.checkpoint_id}  ({entry.rel}, Ep. {entry.epoch}, "
                f"{entry.group}, {entry.arch['decoder']}, frames {entry.frames or 'all'}, curves {entry.domain})"
            )
            model = None
            for eval_set in sets:
                source, label = lightcurve_source(eval_set, entry, ctx)
                run_dirs = {
                    c: output_dir / eval_set.name / c / entry.checkpoint_id
                    for c in args.conventions
                }
                signatures = {
                    c: settings_signature(entry, eval_set, c, label, args) for c in args.conventions
                }
                cached = {
                    c: json.loads((d / "summary.json").read_text(encoding="utf-8"))
                    for c, d in run_dirs.items()
                    if not args.force
                    and (d / "summary.json").exists()
                    and (d / "per_sample.csv").exists()
                }
                #Results of a crashed pool are recomputed.
                cached = {
                    c: d
                    for c, d in cached.items()
                    if not any(
                        re.search(r"Broken|abruptly", str(f.get("status")))
                        for f in d.get("failures", [])
                    )
                }
                if all(cached.get(c, {}).get("signature") == signatures[c] for c in run_dirs):
                    log(f"  {eval_set.name}: already evaluated, reused")
                    lines += [data["line"] for data in cached.values()]
                    continue
                if model is None:
                    try:
                        model = prepare_model(entry, args, device, log)
                    except Exception as exc:
                        #Continue with the next checkpoint.
                        log(f"  ERROR while loading: {type(exc).__name__}: {exc}")
                        break
                log(
                    f"  {eval_set.name}: {len(eval_set.folders)} shapes, curves {label}, SDF {eval_set.sdf_res}^3"
                )
                started = time.perf_counter()
                while True:
                    try:
                        by_convention = evaluate_on_set(
                            entry, model, eval_set, source, args, device, pool, run_dirs, log
                        )
                        break
                    except BrokenExecutor:
                        #A worker died (mostly out of memory): new pool with half the processes.
                        pool.shutdown(wait=False, cancel_futures=True)
                        if args.workers <= 1:
                            raise
                        args.workers //= 2
                        log(
                            f"  A scoring process crashed (mostly memory); {eval_set.name} again with "
                            f"{args.workers} processes"
                        )
                        pool = new_pool()
                minutes = (time.perf_counter() - started) / 60
                for c, rows in by_convention.items():
                    summary = summarize(rows)
                    line = summary_line(entry, eval_set, c, label, summary, run_dirs[c], minutes)
                    summary.update(
                        signature=signatures[c],
                        line=line,
                        checkpoint=str(entry.path),
                        architecture=entry.arch,
                        lightcurves=label,
                        sample_list_sha1=eval_set.list_hash,
                        failures=[
                            {"sample": r["sample"], "status": r.get("status")}
                            for r in rows
                            if r.get("status") != "ok"
                        ],
                    )
                    write_csv(run_dirs[c] / "per_sample.csv", rows, SAMPLE_COLUMNS)
                    (run_dirs[c] / "samples.txt").write_text(
                        "\n".join(map(str, eval_set.folders)) + "\n", encoding="utf-8"
                    )
                    (run_dirs[c] / "summary.json").write_text(
                        json.dumps(summary, indent=2, default=str), encoding="utf-8"
                    )
                    lines.append(line)
                    log(
                        f"    {c:<8} ok {summary['n_ok']}/{summary['n_samples']}  voxel {fmt(line['voxel_mean'])}  side "
                        f"{fmt(line['side_view_mean'])}  box-dice {fmt(line['box_dice_mean'])}  r_max/R "
                        f"{fmt(line['rmax_over_R_mean'])}  | official: Voxel 1-IoU {fmt(line['official_voxel_m1_mean'])}"
                        f"  1-Dice {fmt(line['official_voxel_m2_mean'])}  projection {fmt(line['official_projection_mean'])}"
                        f" (theta 0: {fmt(line['official_projection_theta0_mean'])})  ({minutes:.1f} min)"
                    )
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        write_tables(output_dir, lines, log)


def write_tables(output_dir, lines, log):
    """Write summary_all.csv and print one table per set and convention."""

    if not lines:
        return
    write_csv(output_dir / "summary_all.csv", lines, list(lines[-1]))
    for set_name, convention in sorted({(l["set"], l["convention"]) for l in lines}):
        log(
            f"\n### {set_name} / {convention}\n{'checkpoint':<40} {'Ep.':>5} {'curves':<22} {'ok':>8} {'voxel':>6} "
            f"{'side':>6} {'box-dice':>8} {'r_max/R':>7} {'off.1-IoU':>9} {'off.1-Dice':>10} {'off.Proj':>8}"
        )
        for l in (l for l in lines if l["set"] == set_name and l["convention"] == convention):
            log(
                f"{l['checkpoint_id'][:40]:<40} {str(l['epoch']):>5} {str(l['lc_source'])[:22]:<22} "
                f"{l['n_ok']:>4}/{l['n_samples']:<3} {fmt(l['voxel_mean']):>6} {fmt(l['side_view_mean']):>6} "
                f"{fmt(l['box_dice_mean']):>8} {fmt(l['rmax_over_R_mean']):>7} {fmt(l.get('official_voxel_m1_mean')):>9} "
                f"{fmt(l.get('official_voxel_m2_mean')):>10} {fmt(l.get('official_projection_mean')):>8}"
            )
    log(
        f"\nTable: {output_dir / 'summary_all.csv'}, per shape: <set>/<convention>/<checkpoint>/per_sample.csv"
    )


if __name__ == "__main__":
    main()
