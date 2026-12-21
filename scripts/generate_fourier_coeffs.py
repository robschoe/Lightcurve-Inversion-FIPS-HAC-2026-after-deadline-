"""Compute the Fourier coefficients of the truncated SDF of every sample, the targets of the Fourier decoder.

For every sample folder, the truncated SDF (TAU = 0.1) of the normalized mesh is evaluated on a
periodic 64^3 grid over [-1.25, 1.25)^3 and projected onto K = 12 frequencies per axis. The
coefficients are saved as fourier_K12_G64.npy. Samples whose worker crashes twice are listed in
fourier_crashed.txt.

Usage:
    python scripts/generate_fourier_coeffs.py
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tqdm import tqdm
import trimesh
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lightcurve_fips.training.utils import parse_radius_from_stl
from lightcurve_fips.data.generatedata import load_normalized_mesh
import time
from scipy import ndimage
from scipy.spatial import cKDTree
import open3d as o3d


def signed_distance_o3d(mesh, points):
    """Return the signed distance, positive inside as in trimesh, with the raycasting scene of Open3D."""

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor(np.asarray(mesh.vertices, dtype=np.float32)),
        o3d.core.Tensor(np.asarray(mesh.faces, dtype=np.uint32)),
    )
    #One thread per worker, the parallelism comes from the process pool.
    d = scene.compute_signed_distance(
        o3d.core.Tensor(points.astype(np.float32)), nthreads=1
    ).numpy()
    return -d.astype(np.float64)


K, L, G, TAU = 12, 1.25, 64, 0.1
OUT_NAME = f"fourier_K{K}_G{G}.npy"
N_WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", 16))

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "data" / "dataset"


def axis_basis(t, K, L):
    """Return the real Fourier basis 1, cos(pi k t / L), sin(pi k t / L), k = 1..K, in the order of FourierDecoder."""

    k = np.arange(1, K + 1)
    arg = np.pi / L * t[..., None] * k
    return np.concatenate([np.ones_like(t)[..., None], np.cos(arg), np.sin(arg)], -1)


#Periodic grid over [-L, L)^3, on which the basis functions are orthogonal.
T = np.linspace(-L, L, G + 1)[:-1]
BASIS = axis_basis(T, K, L)
NORM = np.where(np.arange(2 * K + 1) == 0, G, G / 2)
GRID = np.stack(np.meshgrid(T, T, T, indexing="ij"), axis=-1).reshape(-1, 3)


def tsdf_grid(mesh, verbose=False):
    """Return the truncated SDF on GRID, with exact distances only where they can be below TAU."""

    t0 = time.time()
    #Subdivided copy (same surface, short edges) only for the lower bound
    #distance to the nearest vertex - longest edge <= distance to the surface.
    max_edge = 0.05
    vertices, _ = trimesh.remesh.subdivide_to_size(
        mesh.vertices, mesh.faces, max_edge=max_edge, max_iter=20
    )
    d_vertex, _ = cKDTree(vertices).query(GRID)
    near = d_vertex - max_edge < TAU
    if verbose:
        print(
            f"faces {len(mesh.faces)}, near points {near.sum()} ({near.mean():.1%}), {time.time() - t0:.1f} s"
        )

    query = trimesh.proximity.ProximityQuery(mesh)
    sdf = np.empty(len(GRID))
    sdf[near] = signed_distance_o3d(mesh, GRID[near])
    if verbose:
        print(f"exact distances done, {time.time() - t0:.1f} s")

    #Far points are at least TAU from the surface and the grid spacing is below TAU, so the sign
    #cannot change inside a connected far region: one exact test per region is enough.
    labels, n_regions = ndimage.label(~near.reshape(G, G, G))
    labels = labels.ravel()
    values, first = np.unique(labels, return_index=True)
    first, values = first[values > 0], values[values > 0]
    sign_of_region = np.zeros(n_regions + 1)
    sign_of_region[values] = np.sign(signed_distance_o3d(mesh, GRID[first]))
    sdf[~near] = TAU * sign_of_region[labels[~near]]
    if verbose:
        print(f"{n_regions} far regions, total {time.time() - t0:.1f} s")

    if not np.isfinite(sdf).all():
        raise RuntimeError("invalid SDF values")
    return (np.clip(sdf, -TAU, TAU) / TAU).reshape(G, G, G)


def project(f):
    """Return the Fourier coefficients of a field on GRID, exact on the periodic grid."""

    c = np.einsum("xyz,xa->ayz", f, BASIS)
    c = np.einsum("ayz,yb->abz", c, BASIS)
    c = np.einsum("abz,zc->abc", c, BASIS)
    return c / (NORM[:, None, None] * NORM[None, :, None] * NORM[None, None, :])


def coefficients_for_sample(folder):
    """Compute and save the Fourier coefficients of one sample."""

    out_path = folder / OUT_NAME
    if out_path.exists():
        return {"status": "exists", "folder": str(folder)}
    try:
        repaired = sorted(folder.glob("asteroid*_repaired.stl"))
        original = sorted(
            p for p in folder.glob("asteroid*.stl") if not p.stem.endswith("_repaired")
        )
        stl_path = (repaired or original)[0]
        radius = parse_radius_from_stl(stl_path)

        #Same normalization as the SDF samples: x/radius, y/radius, z unchanged.
        mesh = load_normalized_mesh(stl_path, radius)
        if mesh.is_empty:
            return {"status": "skipped", "folder": str(folder), "reason": "empty or not watertight"}

        c = project(tsdf_grid(mesh))

        tmp_path = folder / f".{OUT_NAME[:-4]}.tmp.npy"
        np.save(tmp_path, c.astype(np.float32))
        tmp_path.replace(out_path)
        return {"status": "success", "folder": str(folder)}
    except Exception as exc:
        return {"status": "error", "folder": str(folder), "reason": repr(exc)}


if __name__ == "__main__":
    from concurrent.futures import wait, FIRST_COMPLETED
    from concurrent.futures.process import BrokenProcessPool

    def process(folders, n_workers, on_result):
        """Process the folders with at most n_workers tasks at a time; return the folders running when a worker died."""

        queue = list(reversed(folders))
        suspects = []
        while queue:
            running = {}
            try:
                with ProcessPoolExecutor(
                    max_workers=n_workers, max_tasks_per_child=200
                ) as executor:
                    while queue or running:
                        while queue and len(running) < n_workers:
                            folder = queue.pop()
                            running[executor.submit(coefficients_for_sample, folder)] = folder
                        done, _ = wait(running, return_when=FIRST_COMPLETED)
                        for future in done:
                            folder = running.pop(future)
                            try:
                                on_result(future.result())
                            except BrokenProcessPool:
                                suspects.append(folder)
                                raise
            except BrokenProcessPool:
                suspects += list(running.values())
                print(
                    f"\nWorker died, {len(suspects)} samples under suspicion so far; restarting the pool."
                )
        return suspects

    folders = sorted(
        p for p in DATASET_DIR.rglob("sample*") if p.is_dir() and any(p.glob("asteroid*.stl"))
    )
    todo = [f for f in folders if not (f / OUT_NAME).exists()]
    print(f"Samples: {len(folders)}, still to do: {len(todo)}, workers: {N_WORKERS}")

    counts = {}
    bar = tqdm(total=len(todo))

    def report(result):
        """Count a result and print skipped samples and errors."""

        counts[result["status"]] = counts.get(result["status"], 0) + 1
        if result["status"] in ("skipped", "error"):
            print(f"\n{result['status']}: {result['folder']} | {result.get('reason')}")
        bar.update(1)

    suspects = process(todo, N_WORKERS, report)

    #Retry every suspect alone: whatever crashes its worker again is a defective sample.
    crashed = [folder for folder in suspects if process([folder], 1, report)]
    bar.close()

    if crashed:
        crash_file = PROJECT_ROOT / "fourier_crashed.txt"
        crash_file.write_text("\n".join(str(f) for f in crashed) + "\n")
        print(f"{len(crashed)} samples crash the worker, list in {crash_file}")
    print(counts)
