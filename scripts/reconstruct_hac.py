"""Reconstruct a challenge object from its official Blender lightcurves.

A replacement step renders the reconstruction with render_blender_like.py,
replaces the official binary curves by its binary curves (the intensity curves stay official) and
runs the network again (--impute steps). The step with the smallest deviation of the intensity
curves is kept, step 0 being the plain reconstruction. --tta averages over phase-shifted curves.
With a true shape (--object or --sample), every step is scored with the measures of
evaluate_all_checkpoints.py; use --res-step 256 --res 256 for the values of the batch evaluation.
The JSON file next to the STL lists deviations, scores and timing of every step and the step used.

Usage:
    python scripts/reconstruct_hac.py --checkpoint checkpoints/sdf/best_by_voxel_score_G_blender.pth --object 2 --impute 3 --res-step 256 --res 256 --save-steps results/replacement/G_obj2 --out results/replacement/G_obj2/final.stl
    python scripts/reconstruct_hac.py --checkpoint checkpoints/sdf/best_by_voxel_score_G_blender.pth --binary BINARY.txt --intensity INTENSITY.txt --radius R --out MESH.stl
"""

import argparse
import json
import math
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from lightcurve_fips.models.lightcurve_encoder import LightcurveSDFNet
from lightcurve_fips.data.lightcurves import load_lightcurve
from lightcurve_fips.training.utils import sdf_to_stl
import render_blender_like as RB
import evaluate_all_checkpoints as ev

#28 file columns -> 21 network columns.
KEEP = [4 * d + k for d in range(7) for k in (0, 2, 3)]
GRID_EXTENT = 1.1


def sdf_grid(model, lc, radius_model, res, shifts=(0,), chunk=262144):
    """Predict the SDF on a res^3 grid of the network frame, averaged over the phase shifts of the TTA."""

    device = lc.device
    coords = torch.linspace(-GRID_EXTENT, GRID_EXTENT, res, device=device)
    n = res**3
    total = np.zeros(n, dtype=np.float32)
    frames = lc.shape[-1]
    with torch.inference_mode():
        for s in shifts:
            latent = model.encoder(torch.roll(lc, shifts=-s, dims=-1) if s else lc)
            a = -2.0 * math.pi * s / frames
            ca, sa = math.cos(a), math.sin(a)
            for start in range(0, n, chunk):
                i = torch.arange(start, min(start + chunk, n), device=device)
                x, y, z = coords[i // (res * res)], coords[(i // res) % res], coords[i % res]
                points = torch.stack([ca * x - sa * y, sa * x + ca * y, z], dim=-1).unsqueeze(0)
                total[start : start + len(i)] += (
                    model.decoder(latent, points, radius_model).reshape(-1).float().cpu().numpy()
                )
    return (total / len(shifts)).reshape(res, res, res)


THETAS = ev.parse_thetas("0:30:360")


def gt_metrics(gt_stl, recon_stl, radius):
    """Score a reconstruction with the measures of evaluate_all_checkpoints.py, without and with the convention step."""
    return ev.score_reconstruction(
        str(gt_stl), str(recon_stl), radius, ["raw", "enforce"], 128, 128, 0.02, THETAS
    )


def format_metrics(m):
    """Format the main scores of both conventions for the console."""

    raw, enf = m.get("raw", {}), m.get("enforce", {})
    if enf.get("status") != "ok":
        return f"scoring failed: {enf.get('status')}"
    return (
        f"Dice {enf['shared_box_dice']:.4f} (without convention step {raw.get('shared_box_dice', float('nan')):.4f}), "
        f"unit-box {enf['voxel_score']:.4f}, side view official {enf.get('official_projection', float('nan')):.4f}"
    )


def from_object(args):
    """Return the official Blender curves, the radius and the true shape of the object --object."""

    folder = next(
        iter(sorted(args.hac_raw_dir.glob(f"AsteroidModel{args.object:02d}_shape_*"))), None
    )
    if folder is None:
        raise SystemExit(f"no AsteroidModel{args.object:02d}_shape_* in {args.hac_raw_dir}")
    args.binary = args.binary or next(
        iter(sorted(folder.glob("*/Asteroid*_binary_blender.txt"))), None
    )
    args.intensity = args.intensity or next(
        iter(sorted(folder.glob("*/Asteroid*_intensity_blender.txt"))), None
    )
    args.radius = args.radius or ev.HAC_RADII[args.object]
    truth = args.truth_dir / f"object{args.object}.stl"
    if args.gt is None and truth.exists():
        args.gt = ev.challenge_frame(truth, args.radius, ROOT / "results" / "truth_challenge_frame")


def from_sample_folder(args):
    """Return the curves, the radius and the true shape of the test folder --sample."""

    folder = args.sample
    args.binary = args.binary or next(iter(sorted(folder.glob("lc_bin_*.csv"))), None)
    args.intensity = args.intensity or next(iter(sorted(folder.glob("lc_intens_*.csv"))), None)
    if args.gt is None:
        stls = [
            s
            for s in sorted(folder.glob("*.stl"))
            if not re.search(r"reconstruction|repaired|temporary", s.stem)
        ]
        args.gt = stls[0] if stls else None
    if args.radius is None:
        for path in (args.gt, args.binary):
            match = re.search(r"radius_?([0-9]+(?:\.[0-9]+)?)", path.name) if path else None
            if match:
                args.radius = float(match.group(1))
                break


def render_curves(mesh, camera, size, samples_per_pixel, device, full=False):
    """Render the binary and intensity curves of a mesh in the challenge frame, each divided by its mean."""

    renderer = RB.BlenderLikeRenderer(
        mesh,
        device,
        camera=camera,
        scale=RB.blender_scale(mesh, size),
        samples_per_pixel=samples_per_pixel,
    )
    binary, intensity = renderer.lightcurves()
    binary, intensity = RB.to_columns(binary), RB.to_columns(intensity)
    return (binary, intensity) if full else (binary[:, KEEP], intensity[:, KEEP])


def load_model(path, device):
    """Load a LightcurveSDFNet with MLP decoder and its R_max."""

    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = LightcurveSDFNet(
        num_cameras=checkpoint["num_cameras"],
        latent_dim=checkpoint["latent_dim"],
        num_freqs=checkpoint["num_freqs"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, float(checkpoint["R_max"])


def network_input(lc_bin, lc_intens, device):
    """Stack both lightcurves into the input tensor of the network."""

    #Shape (2, 21, frames).
    lc = np.stack([lc_bin, lc_intens], axis=0).transpose(0, 2, 1)
    return torch.tensor(lc, dtype=torch.float32, device=device).unsqueeze(0)


def rms(a, b):
    """Return the root-mean-square difference of two arrays."""
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def main():
    """Reconstruct one object with all replacement steps and keep the best one."""

    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--binary", type=Path, help="official binary curves (29 columns)")
    p.add_argument("--intensity", type=Path, help="official intensity curves (29 columns)")
    p.add_argument("--radius", type=float, help="R of the model (r_max for z in [-1, 1])")
    p.add_argument(
        "--sample",
        type=Path,
        help="test folder such as data/hac_public/asteroid2: takes the curves, "
        "the true STL (--gt) and R from its file names",
    )
    p.add_argument(
        "--gt", type=Path, help="true STL (challenge frame): print the measures per step"
    )
    p.add_argument(
        "--object", type=int, help="challenge object 1-10: curves, R and true shape (see below)"
    )
    p.add_argument("--hac-raw-dir", type=Path, default=ROOT / "data" / "HAC_data_May_8")
    p.add_argument("--truth-dir", type=Path, default=ROOT / "data" / "hac_truth")
    p.add_argument(
        "--save-steps", type=Path, help="folder for the mesh and the rendered curves of every step"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--impute", type=int, default=1, help="imputation steps (0 = plain reconstruction)"
    )
    p.add_argument(
        "--camera",
        default="perspective",
        choices=["perspective", "orthographic", "mixed"],
        help="camera model of the imputation render (perspective = training data)",
    )
    p.add_argument(
        "--size", type=float, default=RB.BLENDER_SIZE, help="largest extent in Blender units"
    )
    p.add_argument("--samples-per-pixel", type=float, default=4.0)
    p.add_argument(
        "--tta", type=int, default=1, help="number of phase shifts (1 = off, 4 = 0/90/180/270 deg)"
    )
    p.add_argument(
        "--res-step", type=int, default=192, help="grid resolution during the imputation steps"
    )
    p.add_argument("--res", type=int, default=512, help="grid resolution of the final mesh")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.sample:
        from_sample_folder(args)
    if args.object:
        from_object(args)
    if args.binary is None or args.intensity is None or args.radius is None:
        p.error("give --binary, --intensity and --radius, or --sample with a complete test folder")
    device = torch.device(args.device)

    model, r_max = load_model(args.checkpoint, device)
    radius_model = torch.tensor([args.radius / r_max], dtype=torch.float32, device=device)

    official_bin, official_int = load_lightcurve(args.binary), load_lightcurve(args.intensity)
    frames = official_int.shape[0]
    shifts = tuple(round(k * frames / args.tta) for k in range(args.tta))

    lc_bin, steps, best = official_bin, [], None
    with tempfile.TemporaryDirectory() as tmp:
        for k in range(args.impute + 1):
            sdf = sdf_grid(
                model,
                network_input(lc_bin, official_int, device),
                radius_model,
                args.res_step,
                shifts,
            )
            step_stl = Path(tmp) / f"step{k}.stl"
            mesh = sdf_to_stl(
                sdf=sdf, out_path=step_stl, radius=args.radius, grid_extent=GRID_EXTENT
            )
            if mesh is None:
                print(f"step {k}: no surface, stopping")
                break
            t_render = time.perf_counter()
            full_bin, full_int = render_curves(
                mesh, args.camera, args.size, args.samples_per_pixel, device, full=True
            )
            rendered_bin, rendered_int = full_bin[:, KEEP], full_int[:, KEEP]
            step = {
                "step": k,
                "residual_intensity": rms(rendered_int, official_int),
                "residual_binary_vs_official": rms(rendered_bin, official_bin),
                "render_s": round(time.perf_counter() - t_render, 2),
            }
            if args.save_steps:
                args.save_steps.mkdir(parents=True, exist_ok=True)
                shutil.copy(step_stl, args.save_steps / f"step{k}.stl")
                RB.write_csv(args.save_steps / f"step{k}_binary.txt", full_bin)
                RB.write_csv(args.save_steps / f"step{k}_intensity.txt", full_int)
            if args.gt:
                step["scores"] = gt_metrics(args.gt, step_stl, args.radius)
            steps.append(step)
            print(
                f"step {k}: intensity residual {step['residual_intensity']:.4f}, "
                f"binary vs official {step['residual_binary_vs_official']:.4f}"
                + (
                    f" | {format_metrics(step['scores'])} (grid {args.res_step})" if args.gt else ""
                ),
                flush=True,
            )
            if best is None or step["residual_intensity"] < best[0]:
                best = (step["residual_intensity"], k, lc_bin)
            lc_bin = rendered_bin
    if best is None:
        raise SystemExit("no valid reconstruction")

    _, k_best, lc_bin = best
    print(f"using step {k_best} (smallest intensity residual), final grid {args.res}^3", flush=True)
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    sync()
    t0 = time.perf_counter()
    sdf = sdf_grid(
        model, network_input(lc_bin, official_int, device), radius_model, args.res, shifts
    )
    sync()
    t1 = time.perf_counter()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    mesh = sdf_to_stl(sdf=sdf, out_path=args.out, radius=args.radius, grid_extent=GRID_EXTENT)
    timing = {
        "res": args.res,
        "network_s": round(t1 - t0, 3),
        "mesh_s": round(time.perf_counter() - t1, 3),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }
    print(
        f"time on {timing['device']}: network {timing['network_s']} s, mesh {timing['mesh_s']} s (grid {args.res}^3)"
    )
    if mesh is None:
        raise SystemExit("final SDF has no surface")
    log = {
        "checkpoint": str(args.checkpoint),
        "binary": str(args.binary),
        "intensity": str(args.intensity),
        "radius": args.radius,
        "camera": args.camera,
        "size": args.size,
        "tta_shifts": list(shifts),
        "steps": steps,
        "used_step": k_best,
        "out": str(args.out),
        "timing": timing,
        "object": args.object,
        "gt": str(args.gt) if args.gt else None,
    }
    print(
        f"saved {args.out} ({len(mesh.faces)} faces, z {mesh.bounds[0][2]:.3f} .. {mesh.bounds[1][2]:.3f}, "
        f"r_max/R {np.linalg.norm(mesh.vertices[:, :2], axis=1).max() / args.radius:.3f})"
    )
    if args.gt:
        log["final"] = gt_metrics(args.gt, args.out, args.radius)
        print(f"final vs {args.gt.name}: {format_metrics(log['final'])}")
    args.out.with_suffix(".json").write_text(json.dumps(log, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
