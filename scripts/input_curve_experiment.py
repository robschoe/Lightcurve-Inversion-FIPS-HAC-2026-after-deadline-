"""Reconstruct objects with known true shapes from different input curves with one network.

Variants (--variants, all by default): the official curves; synthetic curves of the true shape with
the camera model of the official data, the perspective or the orthographic camera; the official
intensity curves in both channels; and official and synthetic curves mixed per channel. The synthetic
curves come from render_blender_like.py, and the scores are the measures of
evaluate_all_checkpoints.py. --shell D adds the share of points at distance D inside the true surface
that the network puts outside (false_outside) and of points at D outside that it puts inside
(false_inside); a large false_outside means that the reconstruction shrinks.

Usage:
    python scripts/input_curve_experiment.py --checkpoint checkpoints/sdf/best_by_voxel_score_G_blender.pth --objects 1-3 --shell 0.02
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_all_checkpoints as ev
import reconstruct_hac as rh
import render_blender_like as RB
from lightcurve_fips.data.lightcurves import load_lightcurve
from lightcurve_fips.training.utils import sdf_to_stl

VARIANTS = [
    "official",
    "synthetic_official",
    "synthetic_perspective",
    "synthetic_orthographic",
    "official_bin_is_int",
    "official_bin_syn_int",
    "syn_bin_official_int",
]


def mapping(text, kind):
    """Parse a mapping such as 1=8,2=6 into a dictionary."""
    return {int(k): kind(v) for k, v in (item.split("=") for item in text.split(","))}


def shell_errors(
    model, lc, radius_model, mesh, radius, distance, n_points, outside_positive, device
):
    """Return the shares of points at the given distance inside and outside the true surface that lie on the wrong side."""

    np.random.seed(0)
    points, faces = trimesh.sample.sample_surface(mesh, n_points)
    normals = mesh.face_normals[faces]
    scale = np.array([1.0 / radius, 1.0 / radius, 1.0])
    shares = []
    with torch.inference_mode():
        latent = model.encoder(lc)
        #Sign: -1 inside, +1 outside.
        for sign in (-1.0, 1.0):
            query = torch.tensor(
                (points + sign * distance * normals) * scale, dtype=torch.float32, device=device
            )
            sdf = (
                torch.cat(
                    [
                        model.decoder(latent, query[s : s + 100_000][None], radius_model)
                        .reshape(-1)
                        .float()
                        for s in range(0, len(query), 100_000)
                    ]
                )
                .cpu()
                .numpy()
            )
            is_outside = sdf > 0 if outside_positive else sdf < 0
            shares.append(float(is_outside.mean()) if sign < 0 else float((~is_outside).mean()))
    return shares[0], shares[1]


def main():
    """Reconstruct every object from every variant of the input curves and score it."""

    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--objects", default="1-3")
    p.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    p.add_argument("--official-camera", default="1=perspective,2=mixed,3=orthographic")
    p.add_argument(
        "--sizes", default="1=8,2=6,3=8", help="largest extent in Blender units per object"
    )
    p.add_argument("--hac-raw-dir", type=Path, default=Path("data/HAC_data_May_8"))
    p.add_argument("--truth-dir", type=Path, default=Path("data/hac_truth"))
    p.add_argument(
        "--res",
        type=int,
        default=256,
        help="SDF grid (batch evaluation of the challenge objects: 256)",
    )
    p.add_argument("--samples-per-pixel", type=float, default=4.0)
    p.add_argument(
        "--shell",
        type=float,
        default=0.0,
        help="distance for the false inside/outside shares (0 = off)",
    )
    p.add_argument("--shell-points", type=int, default=50_000)
    p.add_argument("--out-dir", type=Path, default=Path("results/inputcurves"))
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    device = torch.device(args.device)
    a, _, b = args.objects.partition("-")
    objects = list(range(int(a), int(b or a) + 1))
    cameras, sizes = mapping(args.official_camera, str), mapping(args.sizes, float)
    model, r_max = rh.load_model(args.checkpoint, device)
    out_dir = ev.resolve_path(args.out_dir) / args.checkpoint.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in objects:
        radius = ev.HAC_RADII[n]
        truth = ev.challenge_frame(
            ev.resolve_path(args.truth_dir) / f"object{n}.stl", radius, out_dir / "truth"
        )
        true_mesh = trimesh.load(truth, force="mesh")
        folder = next(
            iter(sorted(ev.resolve_path(args.hac_raw_dir).glob(f"AsteroidModel{n:02d}_shape_*")))
        )
        official = {
            k: load_lightcurve(next(iter(sorted(folder.glob(f"*/Asteroid*_{k}_blender.txt")))))
            for k in ("binary", "intensity")
        }
        synthetic, own_camera = {}, cameras.get(n, "perspective")
        need = (
            {own_camera}
            if {"synthetic_official", "official_bin_syn_int", "syn_bin_official_int"}
            & set(args.variants)
            else set()
        ) | {
            c
            for v, c in (
                ("synthetic_perspective", "perspective"),
                ("synthetic_orthographic", "orthographic"),
            )
            if v in args.variants
        }
        for camera in sorted(need):
            full_bin, full_int = rh.render_curves(
                true_mesh, camera, sizes.get(n, 8.0), args.samples_per_pixel, device, full=True
            )
            RB.write_csv(out_dir / f"object{n}_{camera}_binary.txt", full_bin)
            RB.write_csv(out_dir / f"object{n}_{camera}_intensity.txt", full_int)
            synthetic[camera] = {"binary": full_bin[:, rh.KEEP], "intensity": full_int[:, rh.KEEP]}
            print(
                f"object {n}: rendered {camera}, deviation from the official curves: binary "
                f"{rh.rms(synthetic[camera]['binary'], official['binary']):.4f}, intensity "
                f"{rh.rms(synthetic[camera]['intensity'], official['intensity']):.4f}",
                flush=True,
            )
        own = synthetic.get(own_camera)
        inputs = {
            "official": (official["binary"], official["intensity"]),
            "synthetic_official": (own["binary"], own["intensity"]) if own else None,
            "synthetic_perspective": (
                tuple(synthetic["perspective"].values()) if "perspective" in synthetic else None
            ),
            "synthetic_orthographic": (
                tuple(synthetic["orthographic"].values()) if "orthographic" in synthetic else None
            ),
            "official_bin_is_int": (official["intensity"], official["intensity"]),
            "official_bin_syn_int": (official["binary"], own["intensity"]) if own else None,
            "syn_bin_official_int": (own["binary"], official["intensity"]) if own else None,
        }
        radius_model = torch.tensor([radius / r_max], dtype=torch.float32, device=device)
        for variant in args.variants:
            if inputs.get(variant) is None:
                continue
            lc = rh.network_input(*inputs[variant], device)
            sdf = rh.sdf_grid(model, lc, radius_model, args.res)
            stl = out_dir / f"object{n}_{variant}.stl"
            mesh = sdf_to_stl(sdf=sdf, out_path=stl, radius=radius, grid_extent=rh.GRID_EXTENT)
            row = {"object": n, "variant": variant, "camera_official_data": cameras.get(n, "")}
            if mesh is None:
                rows.append({**row, "status": "no surface"})
                continue
            scores = rh.gt_metrics(truth, stl, radius)
            enf, raw = scores["enforce"], scores["raw"]
            row.update(
                status=enf.get("status"),
                dice=enf.get("shared_box_dice"),
                dice_raw=raw.get("shared_box_dice"),
                unit_box=enf.get("voxel_score"),
                side_official=enf.get("official_projection"),
                rmax_over_R=float(np.linalg.norm(mesh.vertices[:, :2], axis=1).max() / radius),
                half_height=float(np.ptp(mesh.vertices[:, 2]) / 2.0),
            )
            if args.shell > 0:
                boundary = np.concatenate(
                    [sdf[[0, -1]].ravel(), sdf[:, [0, -1]].ravel(), sdf[:, :, [0, -1]].ravel()]
                )
                row["false_outside"], row["false_inside"] = shell_errors(
                    model,
                    lc,
                    radius_model,
                    true_mesh,
                    radius,
                    args.shell,
                    args.shell_points,
                    np.median(boundary) >= 0,
                    device,
                )
            rows.append(row)
            print(
                f"object {n} {variant:<24} Dice {row.get('dice', float('nan')):.4f} (raw {row.get('dice_raw', float('nan')):.4f})"
                + (
                    f", false outside {row['false_outside']:.3f}, false inside {row['false_inside']:.3f}"
                    if "false_outside" in row
                    else ""
                ),
                flush=True,
            )
    path = out_dir / "inputcurves.csv"
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"\nDice with convention step (tab:inputcurves):\n{'variant':<24} "
        + " ".join(f"obj {n:>5}" for n in objects)
    )
    for variant in args.variants:
        cells = {r["object"]: r.get("dice") for r in rows if r["variant"] == variant}
        print(
            f"{variant:<24} "
            + " ".join(
                f"{cells[n]:9.4f}" if cells.get(n) is not None else f"{'-':>9}" for n in objects
            )
        )
    print(f"\n{path}")


if __name__ == "__main__":
    main()
