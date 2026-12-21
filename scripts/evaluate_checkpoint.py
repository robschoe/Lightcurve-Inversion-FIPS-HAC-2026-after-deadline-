"""Evaluate trained LightcurveSDFNet checkpoints with the project's evaluation methods.

For every sample the checkpoint reconstructs a mesh from the binary and intensity
lightcurves (reconstruct_sdf + sdf_to_stl, as in evaluate_geometry) and compares it
with the ground-truth STL using lightcurve_fips.evaluation.evaluate:

  voxel_score             compare_stl_files -> voxel_similarity: both meshes centered and
                          scaled into a unit box (identical to its dice_score)
  side_view_similarity    side_view_measure, mean over 13 projection directions
  boundary_distance_norm  side_view_measure, normalized symmetric boundary distance
  shared_box_dice / _iou  1 - relative_volume_difference_voxelized: both meshes in the
                          challenge frame (z in [-1, 1], r_max = R), shared box, no re-centering

The architecture (cameras, latent size, positional-encoding frequencies, pooling length,
number of temporal residual blocks) is read from the weights, so checkpoints trained on
fewer lightcurve frames load as well. The number of input frames comes from --frames,
a "num_frames"/"frames" entry in the checkpoint or a "<N>frames" tag in the file name;
otherwise all frames are used.

Examples:
  # first 100 shapes of the validation split stored in the checkpoint
  python scripts/evaluate_checkpoint.py --checkpoint checkpoints/final_model.pth

  # several checkpoints on exactly the same shapes, with a summary table at the end
  python scripts/evaluate_checkpoint.py --checkpoint "checkpoints/*frames*.pth" --num-samples 200

  # own test set (every folder with lc_bin*.csv, lc_intens*.csv and asteroid*.stl)
  python scripts/evaluate_checkpoint.py --checkpoint checkpoints/final_model.pth --samples data/dataset2/test --num-samples 0

Results: evaluation_results/<checkpoint>/per_sample.csv, summary.json, samples.txt
and one line per checkpoint in evaluation_results/summary_all.csv.
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import re
import shutil
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import trimesh

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from lightcurve_fips.data.lightcurves import load_lightcurve  # noqa: E402
from lightcurve_fips.evaluation.evaluate import (  # noqa: E402
    compare_stl_files, load_mesh, make_watertight_with_pymeshfix, relative_volume_difference_voxelized,
)
from lightcurve_fips.models.lightcurve_encoder import (  # noqa: E402
    CircularResidualBlock, LightcurveEncoderResidual, LightcurveSDFNet,
)
from lightcurve_fips.training.utils import reconstruct_sdf, sdf_to_stl  # noqa: E402

RADIUS_PATTERN = re.compile(r"radius([0-9]+(?:\.[0-9]+)?)")

#(column, higher is better)
METRICS = [
    ("voxel_score", True),
    ("side_view_similarity", True),
    ("boundary_distance_norm", False),
    ("shared_box_dice", True),
    ("shared_box_iou", True),
]

SAMPLE_COLUMNS = [
    "sample", "status", "seconds", "radius", "frames_used", "voxel_score", "dice_score",
    "side_view_similarity", "boundary_distance_norm", "boundary_distance_px", "shared_box_dice",
    "shared_box_iou", "rmax_over_R", "half_height", "watertight", "voxels_gt", "voxels_recon",
]

SUMMARY_COLUMNS = [
    "timestamp", "checkpoint", "epoch", "frames", "subsample", "renormalize", "temporal_blocks",
    "n_samples", "n_ok", "n_failed", "voxel_mean", "voxel_median", "side_view_mean",
    "boundary_distance_mean", "shared_box_dice_mean", "shared_box_dice_median",
    "voxel_mean_failures_as_0", "training_overlap", "sample_source", "sample_list_sha1",
    "sdf_res", "voxel_res", "proj_res", "rvd_pitch", "enforce_convention", "results_dir",
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", nargs="+", required=True, help="One or more .pth files or glob patterns.")

    data = parser.add_argument_group("evaluation samples (default: split stored in the checkpoint)")
    data.add_argument("--data-root", default="data/dataset",
                      help="Training dataset, needed to map the stored split indices to folders.")
    data.add_argument("--split", choices=["val", "train"], default="val")
    data.add_argument("--samples", nargs="+", help="Sample folders or folders to search for samples.")
    data.add_argument("--sample-list", help="File with one sample folder per line, e.g. samples.txt of a run.")
    data.add_argument("--num-samples", type=int, default=100, help="Number of samples (0 = all).")

    lc = parser.add_argument_group("lightcurve input")
    lc.add_argument("--frames", type=int, help="Frames per lightcurve the model was trained on.")
    lc.add_argument("--subsample", choices=["stride", "mean", "interp"], default="stride",
                    help="stride: every k-th frame from frame 0; mean: mean of k consecutive frames; "
                         "interp: linear F.interpolate.")
    lc.add_argument("--renormalize", action="store_true", help="Divide each reduced lightcurve by its mean again.")
    lc.add_argument("--dilations", help="Dilations of the temporal blocks, e.g. '1,2,4' (default 1,2,4,...).")
    lc.add_argument("--r-max", type=float, help="Radius normalization (default: R_max of the checkpoint, else 6).")

    rec = parser.add_argument_group("reconstruction and metrics")
    rec.add_argument("--sdf-res", type=int, default=64, help="SDF grid for marching cubes (training validation: 64).")
    rec.add_argument("--grid-extent", type=float, default=1.1)
    rec.add_argument("--chunk", type=int, default=200_000, help="Query points per forward pass.")
    rec.add_argument("--voxel-res", type=int, default=128)
    rec.add_argument("--proj-res", type=int, default=128)
    rec.add_argument("--rvd-pitch", type=float, default=0.02,
                     help="Voxel pitch of the shared-box comparison in normalized units (0 = skip).")
    rec.add_argument("--enforce-convention", action="store_true",
                     help="Stretch reconstructions to r_max = R and z in [-1, 1] before comparing "
                          "(as reconstruct_by_lightcurve.py does for the submission).")

    out = parser.add_argument_group("output")
    out.add_argument("--output-dir", default="evaluation_results")
    out.add_argument("--tag", default="", help="Suffix for the result folder name.")
    out.add_argument("--keep-meshes", action="store_true", help="Keep the reconstructed STL files.")
    out.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def resolve_path(path_str):
    """Relative paths: working directory if the path exists there, else project root."""
    path = Path(path_str).expanduser()
    return path.resolve() if path.is_absolute() or path.exists() else (PROJECT_ROOT / path).resolve()


def expand_checkpoints(patterns):
    """File names and glob patterns (Windows shells do not expand globs)."""
    paths = []
    for pattern in patterns:
        if any(char in pattern for char in "*?["):
            matches = sorted(glob.glob(pattern)) or sorted(glob.glob(str(PROJECT_ROOT / pattern)))
            if not matches:
                raise FileNotFoundError(f"No checkpoint matches {pattern!r}.")
            paths += [Path(match).resolve() for match in matches]
        else:
            path = resolve_path(pattern)
            if not path.is_file():
                raise FileNotFoundError(f"Checkpoint not found: {pattern}")
            paths.append(path)
    return list(dict.fromkeys(paths))


def load_checkpoint(path):
    """Return (state_dict, metadata) of a training checkpoint or a plain state dict."""
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  #PyTorch < 1.13 has no weights_only.
        checkpoint = torch.load(path, map_location="cpu")
    except Exception as exc:
        print(f"  weights_only loading failed ({type(exc).__name__}), retrying with weights_only=False "
              "(only for checkpoints you trust).")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state = checkpoint["model_state_dict"]
        meta = {k: v for k, v in checkpoint.items() if not k.endswith("state_dict")}
    elif isinstance(checkpoint, dict) and checkpoint and all(torch.is_tensor(v) for v in checkpoint.values()):
        state, meta = checkpoint, {}
    else:
        raise ValueError(f"{path.name}: no 'model_state_dict' and not a plain state dict.")

    #Remove prefixes added by torch.compile or DataParallel.
    state = {re.sub(r"^(?:_orig_mod\.|module\.)+", "", k): v for k, v in state.items()}
    return state, meta


def infer_architecture(state, meta):
    """Read the hyperparameters from the tensor shapes of the state dict."""
    def shape(key):
        if key not in state:
            raise KeyError(f"State dict has no '{key}'. Not a LightcurveSDFNet checkpoint?")
        return tuple(state[key].shape)

    hidden, in_channels, _ = shape("encoder.input_projection.0.weight")
    num_modalities = int(meta.get("num_modalities", 2))
    latent_dim = shape("encoder.latent_projection.4.weight")[0]
    pool_length = shape("encoder.latent_projection.1.weight")[1] // shape("encoder.feature_projection.0.weight")[0]

    #Decoder input = latent + 3 coordinates + 2 * 3 * num_freqs encodings + radius.
    num_freqs, remainder = divmod(shape("decoder.fc1.weight")[1] - latent_dim - 4, 6)
    if remainder or in_channels % num_modalities:
        raise ValueError("Unexpected layer sizes in decoder.fc1 or encoder.input_projection.")

    blocks = sorted({int(m.group(1)) for m in (re.match(r"encoder\.temporal_blocks\.(\d+)\.", k) for k in state) if m})
    if blocks != list(range(len(blocks))):
        raise ValueError(f"Unexpected temporal block indices {blocks}.")

    arch = {
        "num_cameras": in_channels // num_modalities,
        "num_modalities": num_modalities,
        "latent_dim": latent_dim,
        "num_freqs": num_freqs,
        "pool_length": pool_length,
        "num_blocks": len(blocks),
        "hidden": hidden,
        "kernel_size": shape("encoder.temporal_blocks.0.conv1.weight")[2] if blocks else 7,
    }

    for key in ("num_cameras", "latent_dim", "num_freqs"):
        if key in meta and int(meta[key]) != arch[key]:
            print(f"  Warning: checkpoint says {key}={meta[key]}, the weights imply {arch[key]} (using the weights).")
    return arch


def build_model(arch, dilations=None):
    """LightcurveSDFNet with pooling and temporal blocks adapted to the checkpoint."""
    model = LightcurveSDFNet(num_cameras=arch["num_cameras"], latent_dim=arch["latent_dim"], num_freqs=arch["num_freqs"])

    if arch["pool_length"] != model.encoder.pool.output_size or arch["num_modalities"] != model.encoder.num_modalities:
        model.encoder = LightcurveEncoderResidual(
            num_cameras=arch["num_cameras"], num_modalities=arch["num_modalities"],
            latent_dim=arch["latent_dim"], pool_length=arch["pool_length"],
        )

    #Models for few frames keep only the first blocks (dilation 1, 2, 4, ...), because circular
    #padding cannot wrap around a lightcurve that is shorter than the padding.
    dilations = dilations or [2 ** i for i in range(arch["num_blocks"])]
    if len(dilations) != arch["num_blocks"]:
        raise ValueError(f"--dilations has {len(dilations)} entries, the checkpoint {arch['num_blocks']} blocks.")

    if [block.conv1.dilation[0] for block in model.encoder.temporal_blocks] != list(dilations):
        model.encoder.temporal_blocks = nn.Sequential(*[
            CircularResidualBlock(channels=arch["hidden"], kernel_size=arch["kernel_size"], dilation=d, dropout=0.05)
            for d in dilations
        ])
    return model


def resolve_frames(cli_frames, meta, path):
    """Number of input frames the model expects and where that number came from."""
    if cli_frames:
        return cli_frames, "--frames"
    for key in ("num_frames", "n_frames", "frames"):
        if meta.get(key):
            return int(meta[key]), f"checkpoint['{key}']"
    match = re.search(r"(\d+)[_-]?frames", path.stem, flags=re.IGNORECASE)
    return (int(match.group(1)), "file name") if match else (None, "")


def subsample_frames(lc, n_frames, mode="stride", renormalize=False):
    """Reduce lightcurves of shape (modalities, cameras, frames) to n_frames frames."""
    total = lc.shape[-1]
    if n_frames is None or n_frames == total:
        return lc.astype(np.float32)
    if not 0 < n_frames < total:
        raise ValueError(f"Cannot reduce {total} frames to {n_frames}.")

    if mode == "stride":
        #Frames 0, k, 2k, ...: the same as rendering only n_frames rotation angles.
        out = lc[..., np.floor(np.arange(n_frames) * total / n_frames).astype(int)]
    elif mode == "mean":
        edges = np.floor(np.arange(n_frames + 1) * total / n_frames).astype(int)
        out = np.stack([lc[..., a:b].mean(axis=-1) for a, b in zip(edges[:-1], edges[1:])], axis=-1)
    else:
        x = torch.from_numpy(np.ascontiguousarray(lc, dtype=np.float32)).reshape(1, -1, total)
        out = F.interpolate(x, size=n_frames, mode="linear", align_corners=False).reshape(*lc.shape[:-1], n_frames).numpy()

    if renormalize:
        out = out / (out.mean(axis=-1, keepdims=True) + 1e-8)
    return out.astype(np.float32)


def find_ground_truth_stl(folder):
    candidates = sorted(p for p in folder.glob("asteroid*.stl")
                        if not any(tag in p.stem for tag in ("_reconstruct", "_repaired", "_temporary")))
    return candidates[0] if candidates else None


def enforce_coordinate_convention(mesh, target_radius):
    """Scale x/y to r_max = target_radius and z to [-1, 1] (as in reconstruct_by_lightcurve.py)."""
    mesh = mesh.copy()
    vertices = mesh.vertices.copy()
    vertices[:, :2] *= target_radius / np.linalg.norm(vertices[:, :2], axis=1).max()
    z_min, z_max = vertices[:, 2].min(), vertices[:, 2].max()
    vertices[:, 2] = (vertices[:, 2] - 0.5 * (z_min + z_max)) * 2.0 / (z_max - z_min)
    mesh.vertices = vertices
    trimesh.repair.fix_normals(mesh, multibody=True)
    return mesh


def select_samples(args, checkpoints):
    """Return (sample folders, all dataset folders or None, description of the source)."""
    folders_all = None

    if args.sample_list:
        lines = resolve_path(args.sample_list).read_text(encoding="utf-8").splitlines()
        folders = [Path(line.strip()) for line in lines if line.strip() and not line.lstrip().startswith("#")]
        source = f"list:{Path(args.sample_list).name}"

    elif args.samples:
        found = set()
        for entry in args.samples:
            root = resolve_path(entry)
            if not root.exists():
                raise FileNotFoundError(f"Sample path not found: {entry}")
            found.update(path.parent for path in root.rglob("lc_bin*.csv"))
        folders = sorted(found)
        #Reproducible random subset, so that a prefix does not favour single batches.
        if 0 < args.num_samples < len(folders):
            picked = np.random.default_rng(0).choice(len(folders), args.num_samples, replace=False)
            folders = [folders[i] for i in sorted(picked)]
        source = "folders:" + ",".join(args.samples)

    else:
        key = f"{args.split}_indices"
        with_split = [(path, meta) for path, _, meta in checkpoints
                      if key in meta and "train_indices" in meta and "val_indices" in meta]
        if not with_split:
            raise SystemExit("No split stored in the checkpoint(s). Use --samples or --sample-list.")

        from lightcurve_fips.data.datasets import AsteroidSDFPointDatasetCombined

        data_root = resolve_path(args.data_root)
        n_points = int(with_split[0][1].get("n_points", 8192))
        print(f"Indexing {data_root} like the training dataset (n_points={n_points}), this can take a while ...")
        folders_all = [Path(s["folder"]) for s in AsteroidSDFPointDatasetCombined(data_root, n_points=n_points).samples]

        for path, meta in with_split:
            if len(meta["train_indices"]) + len(meta["val_indices"]) == len(folders_all):
                folders = [folders_all[i] for i in meta[key]]
                source = f"{args.split}-split:{path.name}"
                break
        else:
            sizes = sorted({len(m["train_indices"]) + len(m["val_indices"]) for _, m in with_split})
            raise SystemExit(f"The dataset has {len(folders_all)} valid samples, the stored split(s) refer to "
                             f"{sizes}. The dataset changed since training, so the indices cannot be mapped to "
                             "folders. Use --samples or --sample-list.")

    if args.num_samples > 0:
        folders = folders[:args.num_samples]
    if not folders:
        raise SystemExit("No evaluation samples found.")
    return folders, folders_all, source


def count_training_overlap(meta, folders, folders_all):
    """Evaluation samples that were training samples of this checkpoint (None = unknown)."""
    if folders_all is None or "train_indices" not in meta or "val_indices" not in meta:
        return None
    if len(meta["train_indices"]) + len(meta["val_indices"]) != len(folders_all):
        return None
    train_folders = {folders_all[i] for i in meta["train_indices"]}
    return sum(folder in train_folders for folder in folders)


def evaluate_sample(model, folder, n_frames, r_max, device, args, mesh_dir):
    """Reconstruct one sample and compare it with its ground truth."""
    bin_files = sorted(folder.glob("lc_bin*.csv"))
    intens_files = sorted(folder.glob("lc_intens*.csv"))
    true_stl = find_ground_truth_stl(folder)
    if not bin_files or not intens_files or true_stl is None:
        raise FileNotFoundError("lc_bin*.csv, lc_intens*.csv or asteroid*.stl missing")

    match = RADIUS_PATTERN.search(true_stl.name) or RADIUS_PATTERN.search(bin_files[0].name)
    if match is None:
        raise ValueError("no 'radius<value>' in the STL or lightcurve file name")
    radius = float(match.group(1))

    lc_bin, lc_intens = load_lightcurve(bin_files[0]), load_lightcurve(intens_files[0])
    if lc_bin.shape != lc_intens.shape:
        raise ValueError(f"lightcurve shapes differ: {lc_bin.shape} vs. {lc_intens.shape}")

    #(frames, cameras) per modality -> (modalities, cameras, frames)
    lc = np.stack([lc_bin, lc_intens], axis=0).transpose(0, 2, 1)
    lc = subsample_frames(lc, n_frames, args.subsample, args.renormalize)

    sdf = reconstruct_sdf(
        model,
        torch.tensor(lc[None], dtype=torch.float32, device=device),
        torch.tensor([radius / r_max], dtype=torch.float32, device=device),
        grid_extent=args.grid_extent, res=args.sdf_res, chunk=args.chunk, device=device,
    )

    name = "_".join(folder.parts[-2:])
    recon_stl = mesh_dir / f"{name}_reconstruction.stl"
    mesh = sdf_to_stl(sdf, recon_stl, radius=radius, grid_extent=args.grid_extent)
    if mesh is None:
        raise RuntimeError("no surface extracted (SDF does not cross zero)")

    row = {
        "radius": radius,
        "frames_used": lc.shape[-1],
        #Extent of the raw reconstruction (1.0 = reaches r_max = R and z = +-1).
        "rmax_over_R": float(np.linalg.norm(mesh.vertices[:, :2], axis=1).max() / radius),
        "half_height": float(np.ptp(mesh.vertices[:, 2]) / 2.0),
    }

    if args.enforce_convention:
        enforce_coordinate_convention(mesh, radius).export(recon_stl)

    #Same repair step as evaluate_geometry.
    row["watertight"] = bool(trimesh.load(recon_stl, force="mesh").is_watertight)
    if not row["watertight"]:
        repaired_stl = mesh_dir / f"{name}_repaired.stl"
        make_watertight_with_pymeshfix(recon_stl, repaired_stl)
        recon_stl = repaired_stl

    vox, side = compare_stl_files(true_stl, recon_stl, voxel_resolution=args.voxel_res,
                                  projection_resolution=args.proj_res, per_axis_normalization=False)
    row.update({
        "voxel_score": vox["voxel_score"],
        "dice_score": vox["dice_score"],
        "voxels_gt": vox["count_A"],
        "voxels_recon": vox["count_B"],
        "side_view_similarity": side["mean_boundary_similarity"],
        "boundary_distance_norm": side["mean_boundary_distance_normalized"],
        "boundary_distance_px": side["mean_boundary_distance_px"],
    })

    if args.rvd_pitch > 0:
        one_minus_iou, one_minus_dice = relative_volume_difference_voxelized(
            load_mesh(true_stl), load_mesh(recon_stl), pitch=args.rvd_pitch)
        row["shared_box_dice"] = 1.0 - float(one_minus_dice)
        row["shared_box_iou"] = 1.0 - float(one_minus_iou)

    return row


def summarize(rows):
    ok_rows = [row for row in rows if row["status"] == "ok"]
    summary = {"n_samples": len(rows), "n_ok": len(ok_rows), "n_failed": len(rows) - len(ok_rows)}

    for metric, higher_is_better in METRICS:
        values = np.array([row[metric] for row in ok_rows if metric in row], dtype=float)
        values = values[np.isfinite(values)]
        if values.size:
            summary[metric] = {
                "mean": float(values.mean()),
                "median": float(np.median(values)),
                "std": float(values.std()),
                "worst_10pct": float(np.percentile(values, 10 if higher_is_better else 90)),
                "n": int(values.size),
            }

    #Failed reconstructions counted as 0, so models that fail more often are not favoured.
    for metric in ("voxel_score", "shared_box_dice"):
        if metric in summary:
            values = [float(np.nan_to_num(row.get(metric, 0.0))) if row["status"] == "ok" else 0.0 for row in rows]
            summary[f"{metric}_mean_failures_as_0"] = float(np.mean(values))
    return summary


def stat(summary, metric, key="mean"):
    return summary.get(metric, {}).get(key, float("nan"))


def fmt(value, digits=4):
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) and np.isfinite(value) else "-"


def summary_csv_path(output_dir):
    """summary_all.csv, or a new file if an existing one has other columns."""
    path = output_dir / "summary_all.csv"
    if path.exists():
        with open(path, newline="", encoding="utf-8") as file:
            if next(csv.reader(file), None) != SUMMARY_COLUMNS:
                path = output_dir / f"summary_all_{datetime.now():%Y%m%d_%H%M%S}.csv"
    return path


def evaluate_checkpoint(path, state, meta, folders, folders_all, source, sample_hash, args, device, output_dir, summary_path):
    arch = infer_architecture(state, meta)
    model = build_model(arch, [int(d) for d in args.dilations.split(",")] if args.dilations else None)
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()

    n_frames, frames_source = resolve_frames(args.frames, meta, path)
    r_max = args.r_max or float(meta.get("R_max", 6.0))
    overlap = count_training_overlap(meta, folders, folders_all)

    suffix = ("" if args.subsample == "stride" else f"__{args.subsample}") + ("__renorm" if args.renormalize else "")
    suffix += ("__enforce" if args.enforce_convention else "") + (f"__{args.tag}" if args.tag else "")
    run_dir = output_dir / f"{path.stem}{suffix}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "samples.txt").write_text("\n".join(str(f) for f in folders) + "\n", encoding="utf-8")
    mesh_dir = run_dir / "meshes" if args.keep_meshes else Path(tempfile.mkdtemp(prefix="lc_eval_"))
    mesh_dir.mkdir(parents=True, exist_ok=True)

    frames_text = f"{n_frames} frames ({frames_source}), subsample={args.subsample}" if n_frames else "all frames"
    print("\n" + "=" * 100)
    print(f"Checkpoint:   {path.name} (epoch {meta.get('epoch', '?')})")
    print(f"Architecture: {arch['num_blocks']} temporal blocks, latent {arch['latent_dim']}, "
          f"num_freqs {arch['num_freqs']}, pool {arch['pool_length']}, cameras {arch['num_cameras']}")
    print(f"Input:        {frames_text}{', renormalized' if args.renormalize else ''}, R_max={r_max:g}")
    if overlap:
        print(f"Warning:      {overlap} of {len(folders)} samples were training samples of this checkpoint.")
    elif overlap == 0:
        print("Split:        none of the samples were training samples of this checkpoint.")
    elif folders_all is not None:
        print("Note:         this checkpoint's split does not match the dataset; overlap with its training data unknown.")

    rows = []
    try:
        for i, folder in enumerate(folders, 1):
            start = time.perf_counter()
            row = {"sample": str(folder)}
            try:
                row.update(evaluate_sample(model, folder, n_frames, r_max, device, args, mesh_dir))
                row["status"] = "ok"
            except Exception as exc:
                row["status"] = f"failed: {type(exc).__name__}: {exc}"
            row["seconds"] = round(time.perf_counter() - start, 2)
            rows.append(row)

            label = f"[{i:4d}/{len(folders)}] {'/'.join(folder.parts[-2:]):<26}"
            if row["status"] == "ok":
                print(f"{label} R={row['radius']:.3f}  voxel={fmt(row['voxel_score'])}  "
                      f"side={fmt(row['side_view_similarity'])}  box-dice={fmt(row.get('shared_box_dice'))}  "
                      f"({row['seconds']:.1f} s)")
            else:
                print(f"{label} {row['status']}")
    finally:
        if not args.keep_meshes:
            shutil.rmtree(mesh_dir, ignore_errors=True)

    summary = summarize(rows)
    frames_used = next((row["frames_used"] for row in rows if row["status"] == "ok"), n_frames)
    summary.update({
        "checkpoint": str(path), "epoch": meta.get("epoch"), "architecture": arch,
        "frames": frames_used, "frames_source": frames_source or "all frames",
        "subsample": args.subsample, "renormalize": args.renormalize, "r_max": r_max,
        "training_overlap": overlap, "sample_source": source, "sample_list_sha1": sample_hash,
        "settings": {k: getattr(args, k) for k in ("sdf_res", "grid_extent", "voxel_res", "proj_res",
                                                   "rvd_pitch", "enforce_convention")},
        "failures": [{"sample": r["sample"], "status": r["status"]} for r in rows if r["status"] != "ok"],
    })

    columns = SAMPLE_COLUMNS + sorted({key for row in rows for key in row} - set(SAMPLE_COLUMNS))
    with open(run_dir / "per_sample.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    with open(run_dir / "summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, default=str)

    line = {
        "timestamp": datetime.now().isoformat(timespec="seconds"), "checkpoint": path.name,
        "epoch": meta.get("epoch"), "frames": frames_used, "subsample": args.subsample,
        "renormalize": args.renormalize, "temporal_blocks": arch["num_blocks"],
        "n_samples": summary["n_samples"], "n_ok": summary["n_ok"], "n_failed": summary["n_failed"],
        "voxel_mean": stat(summary, "voxel_score"), "voxel_median": stat(summary, "voxel_score", "median"),
        "side_view_mean": stat(summary, "side_view_similarity"),
        "boundary_distance_mean": stat(summary, "boundary_distance_norm"),
        "shared_box_dice_mean": stat(summary, "shared_box_dice"),
        "shared_box_dice_median": stat(summary, "shared_box_dice", "median"),
        "voxel_mean_failures_as_0": summary.get("voxel_score_mean_failures_as_0", float("nan")),
        "training_overlap": overlap, "sample_source": source, "sample_list_sha1": sample_hash,
        "sdf_res": args.sdf_res, "voxel_res": args.voxel_res, "proj_res": args.proj_res,
        "rvd_pitch": args.rvd_pitch, "enforce_convention": args.enforce_convention, "results_dir": str(run_dir),
    }
    new_file = not summary_path.exists()
    with open(summary_path, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_COLUMNS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerow(line)

    print("-" * 100)
    print(f"{summary['n_ok']}/{summary['n_samples']} reconstructed, {summary['n_failed']} failed")
    for metric, higher_is_better in METRICS:
        if metric in summary:
            s = summary[metric]
            print(f"  {metric:<24} mean {fmt(s['mean'])}  median {fmt(s['median'])}  std {fmt(s['std'])}  "
                  f"worst 10% {'<=' if higher_is_better else '>='} {fmt(s['worst_10pct'])}")
    print(f"  failures counted as 0:   voxel_score {fmt(summary.get('voxel_score_mean_failures_as_0'))}, "
          f"shared_box_dice {fmt(summary.get('shared_box_dice_mean_failures_as_0'))}")
    print(f"Results: {run_dir}")
    return line


def main():
    args = parse_args()
    device = torch.device(args.device)
    torch.manual_seed(0)

    checkpoints = [(path, *load_checkpoint(path)) for path in expand_checkpoints(args.checkpoint)]
    folders, folders_all, source = select_samples(args, checkpoints)
    sample_hash = hashlib.sha1("\n".join(str(f) for f in folders).encode("utf-8")).hexdigest()[:10]
    print(f"{len(folders)} evaluation samples ({source}, list hash {sample_hash}), device {args.device}")

    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = summary_csv_path(output_dir)

    lines = [evaluate_checkpoint(path, state, meta, folders, folders_all, source, sample_hash,
                                 args, device, output_dir, summary_path)
             for path, state, meta in checkpoints]

    print("\n" + "=" * 100)
    print(f"{'checkpoint':<50} {'frames':>6} {'blocks':>6} {'ok':>8} {'voxel':>7} {'side':>7} {'bdist':>7} {'box-dice':>8}")
    for line in lines:
        name = line["checkpoint"] if len(line["checkpoint"]) <= 50 else "..." + line["checkpoint"][-47:]
        print(f"{name:<50} {str(line['frames']):>6} {line['temporal_blocks']:>6} {line['n_ok']:>4}/{line['n_samples']:<3} "
              f"{fmt(line['voxel_mean']):>7} {fmt(line['side_view_mean']):>7} "
              f"{fmt(line['boundary_distance_mean']):>7} {fmt(line['shared_box_dice_mean']):>8}")
    print(f"voxel = unit-box Dice (compare_stl_files), box-dice = Dice in the shared challenge-frame box. "
          f"Summary lines: {summary_path}")


if __name__ == "__main__":
    main()