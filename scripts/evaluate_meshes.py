"""Score given meshes against the true shapes with the measures of evaluate_all_checkpoints.py.

Methods (--method): the ellipsoid with the semi-axes (R, R, 1) as baseline, the convex hull of the
true shape, or reconstructions from files (--recon PATTERN with the placeholders {n} and {nn} for the
object number and {key} for a validation shape; wildcards allowed). --truth PATTERN compares with
other files instead of the true shapes, and --center shifts every reconstruction onto the centroid
of the true shape. The results have the layout of the batch evaluation, so collect_results.py treats
them like checkpoints.

Usage:
    python scripts/evaluate_meshes.py --method ellipsoid --sets hac410 val --hac-objects 1-10
    python scripts/evaluate_meshes.py --method hull --sets hac410 --hac-objects 1-10
    python scripts/evaluate_meshes.py --method files --label Submission --recon "results/submission/ASTEROID{nn}_RECONSTRUCTION.stl" --hac-objects 4-10
"""

from __future__ import annotations

import argparse
import glob
import json
import multiprocessing
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_all_checkpoints as ev


def resolve_pattern(pattern, obj=None, key=None):
    """Return the file of one sample, with the placeholders filled in and wildcards expanded."""

    text = pattern.format(
        n=obj if obj is not None else "", nn=f"{obj:02d}" if obj is not None else "", key=key or ""
    )
    matches = sorted(glob.glob(text)) if any(c in text for c in "*?[") else [text]
    matches = [m for m in matches if Path(m).exists()]
    return Path(matches[0]) if matches else None


def centroid(mesh):
    """Return the center of mass of a watertight mesh, otherwise its centroid."""
    return np.asarray(mesh.center_mass if mesh.is_watertight else mesh.centroid, float)


def score_sample(true_stl, recon_stl, radius, method, center, conventions, settings, tmp_dir):
    """Score one shape for each convention; runs in a worker process."""

    import trimesh

    true_mesh = trimesh.load(true_stl, force="mesh")
    if method == "ellipsoid":
        mesh = trimesh.creation.icosphere(subdivisions=5)
        mesh.vertices = mesh.vertices * np.array([radius, radius, 1.0])
    elif method == "hull":
        mesh = true_mesh.convex_hull
    else:
        mesh = trimesh.load(recon_stl, force="mesh")
    base = {
        "radius": radius,
        "rmax_over_R": float(np.linalg.norm(mesh.vertices[:, :2], axis=1).max() / radius),
        "half_height": float(np.ptp(mesh.vertices[:, 2]) / 2.0),
    }
    rows = {}
    for convention in conventions:
        work = mesh.copy()
        if convention == "enforce":
            work = ev.enforce_coordinate_convention(work, radius)
        if center:
            shift = centroid(true_mesh) - centroid(work)
            work.apply_translation(shift)
            base_c = {
                "center_shift": float(np.linalg.norm(shift)),
                "center_shift_xy": float(np.linalg.norm(shift[:2])),
            }
        else:
            base_c = {}
        path = (
            Path(tmp_dir)
            / f"{Path(str(true_stl)).stem}_{convention}_{os.getpid()}_{time.time_ns()}.stl"
        )
        work.export(path)
        scored = ev.score_reconstruction(str(true_stl), str(path), radius, ["raw"], *settings)[
            "raw"
        ]
        rows[convention] = {**base, **base_c, **scored}
    return rows


def samples(args, log):
    """Return the samples to score as (set, folder, true STL, radius, object number, key)."""

    out = []
    if "hac410" in args.sets:
        cache = ev.resolve_path(args.output_dir) / "truth_challenge_frame"
        eval_set = ev.released_objects(args, log, cache)
        for folder in eval_set.folders:
            obj = int("".join(c for c in folder.name.split("_")[0] if c.isdigit()))
            out.append(
                ("hac410", folder, eval_set.truth[folder], eval_set.radii[folder], obj, None)
            )
    if "val" in args.sets:
        data_root = ev.resolve_path(args.data_root)
        folders = ev.read_sample_list(
            ev.resolve_path(args.sample_list), data_root if data_root.is_dir() else None
        )
        for folder in folders[: args.num_samples or None]:
            true_stl = ev.find_ground_truth_stl(folder)
            if true_stl is None:
                log(f"  WARNING: no true shape in {folder}")
                continue
            out.append(
                (
                    "val",
                    folder,
                    true_stl,
                    ev.parse_radius(true_stl),
                    None,
                    ev.sample_key(folder).replace("/", "_"),
                )
            )
    return out


def main():
    """Score the meshes of the chosen method on all sets."""

    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add = p.add_argument
    add("--method", required=True, choices=["ellipsoid", "hull", "files"])
    add("--label", help="name in the tables (default: the method; required for files)")
    add("--recon", help="files: pattern of the reconstructions ({n}, {nn}, {key}, wildcards)")
    add("--truth", help="pattern of files that replace the true shapes")
    add(
        "--center",
        action="store_true",
        help="shift onto the centroid of the true shape before scoring",
    )
    add("--sets", nargs="+", default=["hac410"], choices=["hac410", "val"])
    add("--hac-objects", default="4-10")
    add("--hac-raw-dir", default="data/HAC_data_May_8")
    add("--truth-dir", default="data/hac_truth")
    add("--sample-list", default="evaluation_results/checkpoint59_C0_control/samples.txt")
    add("--data-root", default="data/dataset")
    add("--num-samples", type=int, default=0)
    add("--conventions", nargs="+", default=["raw", "enforce"], choices=["raw", "enforce"])
    add("--voxel-res", type=int, default=128)
    add("--proj-res", type=int, default=128)
    add("--rvd-pitch", type=float, default=0.02)
    add("--official-thetas", default="0:30:360")
    add("--output-dir", default="evaluation_results/meshes")
    add("--workers", type=int, help="processes (default: CPUs - 2)")
    add("--force", action="store_true", help="recompute existing results")
    p.set_defaults(hac_sdf_res=0)
    args = p.parse_args()
    if args.method == "files" and not (args.recon and args.label):
        p.error("--method files needs --recon and --label")
    label = args.label or args.method + ("_centered" if args.center else "")
    thetas = [] if args.official_thetas == "none" else ev.parse_thetas(args.official_thetas)
    settings = (args.voxel_res, args.proj_res, args.rvd_pitch, thetas)
    out_root = ev.resolve_path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    log_path = out_root / f"log_{label}_{time.strftime('%Y%m%d_%H%M%S')}.txt"

    def log(text=""):
        """Print a line and append it to the log file."""

        print(text, flush=True)
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(text + "\n")

    todo = [
        s
        for s in samples(args, log)
        if args.force
        or not (out_root / s[0] / args.conventions[-1] / label / "summary.json").exists()
    ]
    if not todo:
        log(f"{label}: everything already evaluated (--force recomputes).")
        return
    workers = args.workers or max(
        1,
        (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1)
        - 2,
    )
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    tmp_dir = Path(tempfile.mkdtemp(prefix="lc_meshes_"))
    log(f"{label}: {len(todo)} shapes, method {args.method}, {workers} processes")
    started, rows = time.perf_counter(), {}
    try:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = {}
            for set_name, folder, true_stl, radius, obj, key in todo:
                truth = resolve_pattern(args.truth, obj, key) if args.truth else true_stl
                recon = resolve_pattern(args.recon, obj, key) if args.recon else None
                if truth is None or (args.method == "files" and recon is None):
                    rows[(set_name, str(folder))] = {
                        c: {
                            "status": f"failed: file missing ({args.truth if truth is None else args.recon})"
                        }
                        for c in args.conventions
                    }
                    continue
                futures[(set_name, str(folder))] = pool.submit(
                    score_sample,
                    str(truth),
                    str(recon) if recon else None,
                    radius,
                    args.method,
                    args.center,
                    args.conventions,
                    settings,
                    str(tmp_dir),
                )
            for key, future in futures.items():
                try:
                    rows[key] = future.result()
                except Exception as exc:
                    #Counted as failed.
                    rows[key] = {
                        c: {"status": f"failed: {type(exc).__name__}: {exc}"}
                        for c in args.conventions
                    }
                first = rows[key][args.conventions[-1]]
                log(
                    f"  {ev.sample_key(key[1]):<40} "
                    + (
                        f"Dice {first.get('shared_box_dice', float('nan')):.3f}  official side view "
                        f"{first.get('official_projection', float('nan')):.3f}"
                        if first.get("status") == "ok"
                        else first.get("status", "")
                    )
                )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    minutes = (time.perf_counter() - started) / 60
    for set_name in sorted({s for s, _ in rows}):
        folders = [f for s, f in rows if s == set_name]
        eval_set = SimpleNamespace(name=set_name)
        entry = SimpleNamespace(
            checkpoint_id=label,
            group="mesh",
            run=label,
            kind=args.method,
            epoch="",
            arch={"decoder": "-"},
            frames=None,
            domain="-",
            meta={},
            path=args.recon or args.method,
        )
        for convention in args.conventions:
            per_sample = [{"sample": f, **rows[(set_name, f)][convention]} for f in folders]
            summary = ev.summarize(per_sample)
            run_dir = out_root / set_name / convention / label
            line = ev.summary_line(entry, eval_set, convention, "-", summary, run_dir, minutes)
            summary.update(
                line=line,
                method=args.method,
                recon=args.recon,
                truth=args.truth,
                center=args.center,
                failures=[
                    {"sample": r["sample"], "status": r.get("status")}
                    for r in per_sample
                    if r.get("status") != "ok"
                ],
            )
            ev.write_csv(
                run_dir / "per_sample.csv",
                per_sample,
                ev.SAMPLE_COLUMNS + ["center_shift", "center_shift_xy"],
            )
            (run_dir / "summary.json").write_text(
                json.dumps(summary, indent=2, default=str), encoding="utf-8"
            )
            log(
                f"{set_name:<7} {convention:<8} ok {summary['n_ok']}/{summary['n_samples']}  Dice "
                f"{ev.fmt(line['box_dice_mean'])}  Unit-Box {ev.fmt(line['voxel_mean'])}  official side view "
                f"{ev.fmt(line['official_projection_mean'])}  -> {run_dir}"
            )


if __name__ == "__main__":
    main()
