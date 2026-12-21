"""Compare the official Blender curves of the challenge objects with the curves of given shapes.

Every shape is rendered with render_blender_like.py and each camera model (perspective, orthographic,
mixed): the true shape, the ellipsoid with the semi-axes (R, R, 1) and every --mesh "LABEL=PATTERN"
({n} and {nn} = object number, wildcards allowed). Each shape is scaled to the size of the object in
Blender units, given by --size and --sizes or fitted to the official curves with --fit-size. The
deviation is the root-mean-square difference per camera, averaged over the 21 cameras, for every
--frames-step-th frame.

Usage:
    python scripts/curve_residuals.py --objects 1-3
    python scripts/curve_residuals.py --objects 1-10 --fit-size 4,5,6,7,8,9,10,12 --mesh "G=results/G/obj{n}.stl"
"""

from __future__ import annotations

import argparse
import csv
import glob
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_all_checkpoints as ev
import render_blender_like as RB

KEEP = [4 * d + k for d in range(7) for k in (0, 2, 3)]
CAMERAS = ("perspective", "orthographic", "mixed")


def object_range(text):
    """Parse an object range such as 4-9 into a list of numbers."""

    a, _, b = text.partition("-")
    return list(range(int(a), int(b or a) + 1))


def find(pattern, n):
    """Return the existing file of object n for a pattern with {n} or {nn}, None if there is none."""

    text = pattern.format(n=n, nn=f"{n:02d}")
    matches = sorted(glob.glob(text)) if any(c in text for c in "*?[") else [text]
    return next((Path(m) for m in matches if Path(m).exists()), None)


def official_curves(raw_dir, n, frame_ids):
    """Load the official binary and intensity curves of object n at the given frames."""

    folder = next(iter(sorted(Path(raw_dir).glob(f"AsteroidModel{n:02d}_shape_*"))))
    curves = {}
    for kind in ("binary", "intensity"):
        path = next(iter(sorted(folder.glob(f"*/Asteroid*_{kind}_blender.txt"))))
        values = np.loadtxt(path, delimiter=",")[:, 1:][frame_ids]
        curves[kind] = values / np.where(values.mean(axis=0) > 0, values.mean(axis=0), 1.0)
    return curves


def deviation(mesh, camera, size, frame_ids, official, device, samples_per_pixel):
    """Render a mesh with one camera model and return its deviation from the official curves."""

    renderer = RB.BlenderLikeRenderer(
        mesh,
        device,
        camera=camera,
        scale=RB.blender_scale(mesh, size),
        samples_per_pixel=samples_per_pixel,
    )
    binary, intensity = renderer.lightcurves(frame_ids)
    out = {}
    for kind, values in (("binary", binary), ("intensity", intensity)):
        rms = np.sqrt(((RB.to_columns(values) - official[kind]) ** 2).mean(axis=0))[KEEP]
        out[f"rms_{kind}"] = float(rms.mean())
    return out


def main():
    """Compute the deviations of all shapes, camera models and objects."""

    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--objects", default="4-9")
    p.add_argument("--mesh", action="append", default=[], help='"LABEL=PATTERN" (repeat)')
    p.add_argument("--no-truth", action="store_true", help="leave out the true shapes")
    p.add_argument(
        "--enforce",
        action="store_true",
        help="apply the convention step to the reconstructions first",
    )
    p.add_argument("--hac-raw-dir", default="data/HAC_data_May_8")
    p.add_argument("--truth-dir", default="data/hac_truth")
    p.add_argument(
        "--size", type=float, default=8.0, help="largest extent in Blender units (all objects)"
    )
    p.add_argument("--sizes", default="2=6", help="per object, e.g. '2=6,9=7.5' (overrides --size)")
    p.add_argument(
        "--fit-size", help="comma list of sizes: use the size at which the true shape fits best"
    )
    p.add_argument("--frames-step", type=int, default=4)
    p.add_argument("--samples-per-pixel", type=float, default=4.0)
    p.add_argument("--cameras", nargs="+", default=list(CAMERAS), choices=CAMERAS)
    p.add_argument("--out-dir", default="results/curve_residuals")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    device, out_dir = torch.device(args.device), ev.resolve_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame_ids = list(range(0, RB.FRAMES, args.frames_step))
    rows, fit_rows = [], []
    for n in object_range(args.objects):
        radius, shapes = ev.HAC_RADII[n], {}
        sizes = {
            int(k): float(v) for k, v in (item.split("=") for item in args.sizes.split(",") if item)
        }
        size, truth_file = (
            sizes.get(n, args.size),
            ev.resolve_path(args.truth_dir) / f"object{n}.stl",
        )
        official = official_curves(ev.resolve_path(args.hac_raw_dir), n, frame_ids)
        if truth_file.exists() and not args.no_truth:
            shapes["TRUE"] = trimesh.load(
                ev.challenge_frame(truth_file, radius, out_dir / "truth"), force="mesh"
            )
            if args.fit_size:
                fits = [
                    {
                        "object": n,
                        "size_blender_units": float(s_try),
                        "camera": camera,
                        **deviation(
                            shapes["TRUE"],
                            camera,
                            float(s_try),
                            frame_ids,
                            official,
                            device,
                            args.samples_per_pixel,
                        ),
                    }
                    for s_try in args.fit_size.split(",")
                    for camera in args.cameras
                ]
                fit_rows.extend(fits)
                best = min(fits, key=lambda r: r["rms_intensity"])
                size = best["size_blender_units"]
                print(
                    f"object {n}: true shape fits best at size {size:g} ({best['camera']}, RMS intensity "
                    f"{best['rms_intensity']:.4f})",
                    flush=True,
                )
        ellipsoid = trimesh.creation.icosphere(subdivisions=5)
        ellipsoid.vertices = ellipsoid.vertices * np.array([radius, radius, 1.0])
        shapes["ellipsoid"] = ellipsoid
        for spec in args.mesh:
            label, pattern = spec.split("=", 1)
            path = find(pattern, n)
            if path is None:
                print(f"object {n}: {label} not found ({pattern})")
                continue
            mesh = trimesh.load(path, force="mesh")
            shapes[label] = ev.enforce_coordinate_convention(mesh, radius) if args.enforce else mesh
        print(f"\nobject {n} (R {radius}, size {size:.3g} Blender units): RMS intensity / binary")
        for label, mesh in shapes.items():
            cells = []
            for camera in args.cameras:
                d = deviation(
                    mesh, camera, size, frame_ids, official, device, args.samples_per_pixel
                )
                rows.append(
                    {"object": n, "label": label, "camera": camera, "size_blender_units": size, **d}
                )
                cells.append(f"{camera[:5]} {d['rms_intensity']:.4f} / {d['rms_binary']:.4f}")
            print(f"  {label:<14} " + "   ".join(cells), flush=True)
        true_rows = [r for r in rows if r["object"] == n and r["label"] == "TRUE"]
        if true_rows:
            best = min(true_rows, key=lambda r: r["rms_intensity"])
            print(f"  camera model of the official curves (true shape fits best): {best['camera']}")
    if fit_rows:
        with open(out_dir / "size_fit.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(fit_rows[0]))
            writer.writeheader()
            writer.writerows(fit_rows)
    path = out_dir / "curve_residuals.csv"
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n{path}")


if __name__ == "__main__":
    main()
