"""Render lightcurves like the official Blender curves of the challenge.

The renderer uses the perspective Blender camera
(50 mm lens, 36 mm sensor, horizontal distance 20 Blender units; orthographic and mixed cameras as
options), scales the mesh to Blender units, samples surface points by area, removes hidden and
back-facing points, computes shadows with a shadow map, shades with 255 sRGB(cos i / pi) and sums
all grey values for the intensity curves. The binary curves count the pixels above the Otsu threshold
of frame 0. The output has the CSV format of the first renderer: 28 columns, each divided by its mean.

Usage:
    python scripts/render_blender_like.py --compare-hac ../HAC_data_May_8
    python scripts/render_blender_like.py --batches 1-200 --in-place
    python scripts/render_blender_like.py --sample-list evaluation_results/<run>/samples.txt --in-place
    python scripts/render_blender_like.py --restore
    python scripts/render_blender_like.py --batches 1-200 --in-place --no-backup --samples-per-pixel 4 --skip-done --max-hours 23
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
import trimesh

FRAMES = 360
IMAGE_SIZE = 256
SAMPLES_PER_PIXEL = 6.0
LIGHT_DIRECTION = (-1.0, 0.0, 0.0)
FOCAL_MM, SENSOR_MM = 50.0, 36.0
#Horizontal distance between camera and rotation axis in Blender units.
CAMERA_DISTANCE = 20.0
#Largest bounding-box extent of the object in Blender units.
BLENDER_SIZE = 8.0
#Grey offset added per black pixel.
DITHER_BLACK = 0.0
SHADOW_BIAS, SHADOW_SLOPE = 1.0, 1.0
AZIMUTHS = (0, 45, 90, 135, 225, 270, 315)
ELEVATION = {0: 21, 45: 26, 90: 26, 135: 26, 225: 24, 270: 24, 315: 24}
RADIUS_PATTERN = re.compile(r"radius([0-9]+(?:\.[0-9]+)?)")
#Written into each sample folder after rendering (for --skip-done).
MARKER = "lc_blender.json"


def camera_setup():
    """Return the 21 cameras in the column order of the official files: centre, top and bottom per azimuth."""

    views, rights, ups, elevations, centre = [], [], [], [], []
    for azimuth in AZIMUTHS:
        for mode in (0, 1, -1):
            elevation = math.radians(ELEVATION[azimuth]) * mode
            angle_xy = (azimuth / 360.0 + 0.5) * 2.0 * math.pi
            view = np.array(
                [
                    math.cos(angle_xy) * math.cos(elevation),
                    math.sin(angle_xy) * math.cos(elevation),
                    math.sin(elevation),
                ]
            )
            right = np.cross(view, [0.0, 0.0, 1.0])
            right /= np.linalg.norm(right)
            up = np.cross(right, view)
            up /= np.linalg.norm(up)
            views.append(view)
            rights.append(right)
            ups.append(up)
            elevations.append(elevation)
            centre.append(mode == 0)
    return np.array(views), np.array(rights), np.array(ups), np.array(elevations), np.array(centre)


def sample_surface(mesh, n_points, seed=0):
    """Sample points uniformly by area, each with the normal of its triangle."""

    rng = np.random.default_rng(seed)
    triangles = mesh.triangles
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    area = 0.5 * np.linalg.norm(cross, axis=1)
    keep = area > 1e-14
    triangles, cross, area = triangles[keep], cross[keep], area[keep]
    face = rng.choice(len(area), size=n_points, p=area / area.sum())
    r1, r2 = np.sqrt(rng.random(n_points)), rng.random(n_points)
    points = (
        triangles[face, 0] * (1 - r1)[:, None]
        + triangles[face, 1] * (r1 * (1 - r2))[:, None]
        + triangles[face, 2] * (r1 * r2)[:, None]
    )
    normals = cross[face] / (2.0 * area[face])[:, None]
    return points, normals, float(area.sum())


def otsu_threshold(histogram):
    """Return the Otsu threshold of a 256-bin histogram (first maximum, as in skimage and OpenCV), 0 for one grey level."""

    p = histogram / max(histogram.sum(), 1.0)
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    denominator = omega * (1.0 - omega)
    sigma = np.zeros(256)
    valid = denominator > 1e-12
    sigma[valid] = (mu[-1] * omega[valid] - mu[valid]) ** 2 / denominator[valid]
    if not valid.any() or sigma.max() <= 0:
        return 0
    return int(np.argmax(sigma))


class BlenderLikeRenderer:
    """Renderer of the 21 camera views of a rotating mesh, set up like the Blender scenes of the challenge."""

    def __init__(
        self,
        mesh,
        device,
        camera="perspective",
        image_size=IMAGE_SIZE,
        frames=FRAMES,
        scale=1.0,
        shadows=True,
        samples_per_pixel=SAMPLES_PER_PIXEL,
        light=LIGHT_DIRECTION,
        seed=0,
    ):
        """Sample the surface and set up cameras, light and image grid; scale = Blender units per mesh unit."""

        self.device, self.camera, self.size, self.frames, self.shadows = (
            device,
            camera,
            image_size,
            frames,
            shadows,
        )
        views, rights, ups, elevations, centre = camera_setup()
        #Horizontal camera distance in mesh units.
        self.distance = CAMERA_DISTANCE / scale
        self.focal_px = image_size * FOCAL_MM / SENSOR_MM
        #Same field of view as the lens at the axis.
        self.ortho_scale = 2.0 * self.distance * (0.5 * SENSOR_MM / FOCAL_MM)
        ortho = np.full(len(views), camera == "orthographic")
        if camera == "mixed":
            ortho = centre.copy()
        self.ortho = ortho
        pixel = min(self.distance / self.focal_px, self.ortho_scale / image_size)
        n_points = int(samples_per_pixel * mesh.area / pixel**2)
        points, normals, _ = sample_surface(mesh, n_points, seed)
        self.n_points = n_points
        f32 = dict(dtype=torch.float32, device=device)
        self.points = torch.tensor(points, **f32)
        self.normals = torch.tensor(normals, **f32)
        self.views, self.rights, self.ups = (torch.tensor(a, **f32) for a in (views, rights, ups))
        #Along the view axis.
        self.cam_distance = torch.tensor(self.distance / np.cos(elevations), **f32)
        self.ortho_t = torch.tensor(ortho, device=device)
        light = np.asarray(light, float)
        light /= np.linalg.norm(light)
        a = np.cross(light, [0.0, 0.0, 1.0])
        a /= np.linalg.norm(a)
        b = np.cross(a, light)
        self.light, self.shadow_a, self.shadow_b = (torch.tensor(v, **f32) for v in (light, a, b))
        self.bound = float(np.linalg.norm(points, axis=1).max())

    def render(self, frame, camera_ids=None):
        """Return the grey images (cameras, size, size) of one rotation frame as int64."""

        device, size = self.device, self.size
        camera_ids = (
            torch.arange(len(self.views), device=device)
            if camera_ids is None
            else torch.as_tensor(camera_ids, device=device)
        )
        batch = len(camera_ids)
        #Rotation, lighting and shadows once per frame (shape 1 x points), cameras broadcast below.
        angle = -2.0 * math.pi * frame / self.frames
        cos, sin = math.cos(angle), math.sin(angle)
        px, py, pz = (
            self.points[:, 0][None, :],
            self.points[:, 1][None, :],
            self.points[:, 2][None, :],
        )
        nx, ny, nz = (
            self.normals[:, 0][None, :],
            self.normals[:, 1][None, :],
            self.normals[:, 2][None, :],
        )
        x = cos * px - sin * py
        y = sin * px + cos * py
        z = pz
        mx = cos * nx - sin * ny
        my = sin * nx + cos * ny
        mz = nz

        light_cos = (mx * self.light[0] + my * self.light[1] + mz * self.light[2]).clamp_min(0.0)
        if self.shadows:
            light_cos = light_cos * self._lit(x, y, z, light_cos)
        linear = (light_cos / math.pi).clamp(0.0, 1.0)
        grey = torch.round(
            255.0
            * torch.where(
                linear <= 0.0031308,
                12.92 * linear,
                1.055 * linear.clamp_min(1e-12) ** (1.0 / 2.4) - 0.055,
            )
        ).long()
        grey = grey.expand(batch, -1)

        view, right, up = self.views[camera_ids], self.rights[camera_ids], self.ups[camera_ids]
        along = x * view[:, 0:1] + y * view[:, 1:2] + z * view[:, 2:3]
        across = x * right[:, 0:1] + y * right[:, 1:2] + z * right[:, 2:3]
        upward = x * up[:, 0:1] + y * up[:, 1:2] + z * up[:, 2:3]
        normal_view = mx * view[:, 0:1] + my * view[:, 1:2] + mz * view[:, 2:3]
        ortho = self.ortho_t[camera_ids][:, None]
        distance = self.cam_distance[camera_ids][:, None]
        depth = (distance - along).clamp_min(1e-6)
        scale = torch.where(
            ortho, torch.full_like(depth, size / self.ortho_scale), self.focal_px / depth
        )
        col = torch.floor(across * scale + size / 2).long()
        row = torch.floor(upward * scale + size / 2).long()
        #Back-face culling: orthographic n.v > 0, perspective n.(camera - p) > 0.
        facing = (
            torch.where(ortho, normal_view, normal_view * distance - (mx * x + my * y + mz * z)) > 0
        )
        inside = facing & (col >= 0) & (col < size) & (row >= 0) & (row < size)

        n_pixels = size * size
        index = (
            torch.where(inside, row * size + col, torch.zeros_like(col))
            + torch.arange(batch, device=device)[:, None] * n_pixels
        )
        #Larger means nearer.
        key = torch.where(inside, along, torch.full_like(along, -1e30))
        zbuffer = torch.full((batch * n_pixels,), -1e30, dtype=torch.float32, device=device)
        zbuffer.scatter_reduce_(
            0, index.reshape(-1), key.reshape(-1), reduce="amax", include_self=True
        )
        front = inside & (key >= zbuffer[index] - 1e-6 * self.bound)
        image = torch.zeros(batch * n_pixels, dtype=torch.long, device=device)
        image.scatter_reduce_(
            0,
            index.reshape(-1),
            torch.where(front, grey, torch.zeros_like(grey)).reshape(-1),
            reduce="amax",
            include_self=True,
        )
        return image.reshape(batch, size, size)

    def _lit(self, x, y, z, light_cos):
        """Return 1 where a point is not shadowed, from a shadow map along the light."""

        batch, res = x.shape[0], 2 * self.size
        extent = 2.04 * self.bound
        pixel = extent / res
        u = torch.floor(
            (x * self.shadow_a[0] + y * self.shadow_a[1] + z * self.shadow_a[2]) / extent * res
            + res / 2
        )
        v = torch.floor(
            (x * self.shadow_b[0] + y * self.shadow_b[1] + z * self.shadow_b[2]) / extent * res
            + res / 2
        )
        index = (u.clamp(0, res - 1) * res + v.clamp(0, res - 1)).long() + torch.arange(
            batch, device=self.device
        )[:, None] * res * res
        height = x * self.light[0] + y * self.light[1] + z * self.light[2]
        top = torch.full((batch * res * res,), -1e30, dtype=torch.float32, device=self.device)
        top.scatter_reduce_(
            0, index.reshape(-1), height.reshape(-1), reduce="amax", include_self=True
        )
        c = light_cos.clamp(0.05, 1.0)
        tolerance = pixel * (
            SHADOW_BIAS + SHADOW_SLOPE * torch.sqrt((1.0 - c * c).clamp_min(0.0)) / c
        )
        return (height >= top[index] - tolerance).float()

    def lightcurves(self, frame_ids=None):
        """Return the binary and intensity curves, each (frames, 21) before normalization."""

        frame_ids = list(range(self.frames)) if frame_ids is None else list(frame_ids)
        n_cam = len(self.views)
        reference = self.render(0)
        thresholds = []
        for c in range(n_cam):
            hist = (
                torch.bincount(reference[c].reshape(-1), minlength=256)[:256]
                .cpu()
                .numpy()
                .astype(float)
            )
            thresholds.append(otsu_threshold(hist))
        thresholds = torch.tensor(thresholds, device=self.device)[:, None]
        binary = np.zeros((len(frame_ids), n_cam))
        intensity = np.zeros_like(binary)
        for j, frame in enumerate(frame_ids):
            flat = (reference if frame == 0 else self.render(frame)).reshape(n_cam, -1)
            black = (flat == 0).sum(dim=1).float()
            intensity[j] = (flat.sum(dim=1).float() + DITHER_BLACK * black).cpu().numpy()
            binary[j] = (flat > thresholds).sum(dim=1).cpu().numpy()
        return binary, intensity


def to_columns(values):
    """Convert 21 cameras into the 28 columns of the official files, each divided by its mean."""

    order = [k for d in range(7) for k in (3 * d, 3 * d, 3 * d + 1, 3 * d + 2)]
    out = values[:, order]
    mean = out.mean(axis=0, keepdims=True)
    mean[mean == 0] = 1.0
    return out / mean


def blender_scale(mesh, size=BLENDER_SIZE):
    """Return the Blender units per mesh unit for which the largest bounding-box extent becomes size."""
    return size / float(np.max(mesh.bounds[1] - mesh.bounds[0]))


def render_stl(
    stl_path,
    device,
    camera="perspective",
    size=BLENDER_SIZE,
    frames=FRAMES,
    image_size=IMAGE_SIZE,
    shadows=True,
    samples_per_pixel=SAMPLES_PER_PIXEL,
):
    """Render the binary and intensity curves of an STL file in the 28-column format."""

    mesh = trimesh.load(stl_path, force="mesh")
    renderer = BlenderLikeRenderer(
        mesh,
        device,
        camera=camera,
        image_size=image_size,
        frames=frames,
        scale=blender_scale(mesh, size),
        shadows=shadows,
        samples_per_pixel=samples_per_pixel,
    )
    binary, intensity = renderer.lightcurves()
    return to_columns(binary), to_columns(intensity), renderer.n_points


def write_csv(path, values):
    """Write curves with a frame column as CSV, like the first renderer."""

    frame = np.arange(1, values.shape[0] + 1)[:, None]
    np.savetxt(
        path,
        np.concatenate([frame, values], axis=1),
        delimiter=",",
        fmt=["%d"] + ["%.8f"] * values.shape[1],
    )


def compare_hac(hac_dir, device, camera, frames_step):
    """Print the RMS deviation per camera from the official curves of the public objects."""

    hac_dir = Path(hac_dir)
    cameras = {1: camera or "perspective", 2: camera or "mixed", 3: camera or "orthographic"}
    for m in (1, 2, 3):
        folder = hac_dir / f"AsteroidModel0{m}_shape_public"
        mesh = trimesh.load(folder / f"asteroid{m}.stl", force="mesh")
        renderer = BlenderLikeRenderer(mesh, device, camera=cameras[m], scale=1.0)
        frame_ids = list(range(0, FRAMES, frames_step))
        start = time.perf_counter()
        binary, intensity = renderer.lightcurves(frame_ids)
        rows = []
        for kind, values in (("binary", binary), ("intensity", intensity)):
            official = np.loadtxt(
                folder
                / f"Asteroid{m}_lightcurve_data"
                / f"Asteroid0{m}_lightcurve_{kind}_blender.txt",
                delimiter=",",
            )[frame_ids, 1:]
            ours = to_columns(values)
            o = official / np.where(
                official.mean(axis=0, keepdims=True) > 0, official.mean(axis=0, keepdims=True), 1
            )
            rms = np.sqrt(((ours - o) ** 2).mean(axis=0))[
                [k for d in range(7) for k in (4 * d, 4 * d + 2, 4 * d + 3)]
            ]
            rows.append((kind, rms))
        print(
            f"model {m} ({cameras[m]}, {renderer.n_points} points, {time.perf_counter() - start:.0f} s): "
            + " | ".join(
                f"{kind} mean {rms.mean():.4f}, per azimuth "
                + " ".join(
                    f"{az}:{rms[3 * d:3 * d + 3].mean():.3f}" for d, az in enumerate(AZIMUTHS)
                )
                for kind, rms in rows
            ),
            flush=True,
        )


def main():
    """Render the selected samples or compare with the official curves."""

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--compare-hac", type=Path, help="HAC_data_May_8 folder: check against models 1-3."
    )
    parser.add_argument(
        "--frames-step", type=int, default=4, help="--compare-hac: every n-th frame."
    )
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/dataset"))
    parser.add_argument("--batches", nargs="+", default=[])
    parser.add_argument(
        "--sample-list",
        type=Path,
        help="File with one sample folder per line, e.g. samples.txt of evaluate_checkpoint.py.",
    )
    parser.add_argument(
        "--in-place", action="store_true", help="Replace the curves (backup in --backup-dir)."
    )
    parser.add_argument(
        "--out-dir", type=Path, help="Write the curves into a mirrored folder structure instead."
    )
    parser.add_argument(
        "--restore",
        action="store_true",
        help="Copy all CSVs from --backup-dir back into --dataset-dir (undo --in-place).",
    )
    parser.add_argument("--backup-dir", type=Path, default=Path("data/lc_backup_before_blender"))
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="--in-place without copying the old CSVs (~230 kB per sample). The old curves are "
        "still in data/lc_cache.npy if you rename it before running build_lc_cache.py.",
    )
    parser.add_argument("--camera", choices=["perspective", "orthographic", "mixed"], default=None)
    parser.add_argument(
        "--size", type=float, default=BLENDER_SIZE, help="Largest extent in Blender units."
    )
    parser.add_argument(
        "--samples-per-pixel",
        type=float,
        default=SAMPLES_PER_PIXEL,
        help="Surface samples per pixel^2 (6 = reference, 4 = about 38%% faster).",
    )
    parser.add_argument(
        "--skip-done",
        action="store_true",
        help=f"Skip samples that already carry {MARKER} with the same settings (resume).",
    )
    parser.add_argument(
        "--max-hours",
        type=float,
        default=0.0,
        help="Stop cleanly after this many hours (0 = no limit); continue later with --skip-done.",
    )
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_grad_enabled(False)

    if args.compare_hac:
        compare_hac(args.compare_hac, device, args.camera, args.frames_step)
        return

    if args.restore:
        restored = 0
        for old in sorted(args.backup_dir.rglob("lc_*.csv")):
            target = args.dataset_dir / old.relative_to(args.backup_dir)
            target.write_bytes(old.read_bytes())
            restored += 1
        print(
            f"{restored} CSVs restored from {args.backup_dir}; run scripts/build_lc_cache.py again if needed."
        )
        return

    if not (args.in_place or args.out_dir):
        parser.error("use --in-place or --out-dir (or --compare-hac / --restore)")
    folders = []
    for spec in args.batches:
        first, _, last = spec.partition("-")
        for batch in range(int(first), int(last or first) + 1):
            root = args.dataset_dir / f"batch{batch}"
            if root.is_dir():
                folders += sorted(p for p in root.glob("sample*") if p.is_dir())
    if args.sample_list:
        for line in args.sample_list.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                folder = Path(line)
                if not folder.is_dir():
                    #Path of another machine: keep batchX/sampleY and look it up in --dataset-dir.
                    parts = line.replace("\\", "/").rstrip("/").split("/")
                    folder = args.dataset_dir / parts[-2] / parts[-1]
                folders.append(folder)

    settings = {
        "camera": args.camera or "perspective",
        "size": args.size,
        "samples_per_pixel": args.samples_per_pixel,
        "image_size": IMAGE_SIZE,
        "frames": FRAMES,
    }

    def target_of(folder):
        """Return the output folder of a sample folder."""
        return folder if args.in_place else args.out_dir / folder.parent.name / folder.name

    if args.skip_done:
        pending = []
        for folder in folders:
            try:
                if json.loads((target_of(folder) / MARKER).read_text(encoding="utf-8")) == settings:
                    continue
            except (OSError, ValueError):
                pass
            pending.append(folder)
        print(
            f"{len(folders) - len(pending)} of {len(folders)} samples already rendered with these settings, "
            f"{len(pending)} to go",
            flush=True,
        )
        folders = pending

    start, done = time.perf_counter(), 0
    for folder in folders:
        if args.max_hours and time.perf_counter() - start > args.max_hours * 3600:
            print(
                f"Time limit reached after {done} samples; {len(folders) - done} left. "
                "Run the same command with --skip-done to continue.",
                flush=True,
            )
            break
        stls = sorted(
            p
            for p in folder.glob("asteroid*.stl")
            if not any(t in p.stem for t in ("_reconstructed", "_repaired", "_temporary"))
        )
        if not stls:
            print(f"no STL in {folder}")
            continue
        binary, intensity, _ = render_stl(
            stls[0],
            device,
            camera=settings["camera"],
            size=args.size,
            samples_per_pixel=args.samples_per_pixel,
        )
        names = []
        for prefix in ("lc_bin", "lc_intens"):
            existing = sorted(folder.glob(f"{prefix}*.csv"))
            names.append(existing[0].name if existing else f"{prefix}_{stls[0].name}.csv")
        target = target_of(folder)
        target.mkdir(parents=True, exist_ok=True)
        if args.in_place and not args.no_backup:
            backup = args.backup_dir / folder.parent.name / folder.name
            backup.mkdir(parents=True, exist_ok=True)
            for name in names:
                if (folder / name).is_file() and not (backup / name).is_file():
                    (backup / name).write_bytes((folder / name).read_bytes())
        write_csv(target / names[0], binary)
        write_csv(target / names[1], intensity)
        #Marker last: a sample interrupted while writing is rendered again by --skip-done.
        (target / MARKER).write_text(json.dumps(settings), encoding="utf-8")
        done += 1
        if done % 100 == 0 or done == len(folders):
            elapsed = time.perf_counter() - start
            eta = elapsed / done * (len(folders) - done) / 3600
            print(
                f"{done}/{len(folders)} samples, {elapsed:.0f} s, {elapsed / done:.2f} s per sample, "
                f"about {eta:.1f} h left",
                flush=True,
            )


if __name__ == "__main__":
    main()
