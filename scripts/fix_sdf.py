"""Check the SDF samples of each shape and draw them again until they describe the shape well enough.

The shape is reconstructed from its samples on a grid and compared with the mesh by the voxel score.
The samples are drawn again until the score reaches voxel_goal or max_attempts is reached."""

import numpy as np
from scipy.spatial import cKDTree
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lightcurve_fips.training.utils import sdf_to_stl,parse_radius_from_stl
import re
from lightcurve_fips.evaluation.evaluate import compare_stl_files
from lightcurve_fips.data.generatedata import sample_multiple_sdf_sets_from_loaded_mesh2,load_normalized_mesh
from lightcurve_fips.data.datasets import get_batch_number
import trimesh
from concurrent.futures import ProcessPoolExecutor
import os
import shutil

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

#Delete sample folders whose samples never reach voxel_goal.
DELETE_FAILED = False

def sdf_samples_to_grid(
    points,
    sdf_values,
    resolution=64,
    k_neighbors=8,
    chunk_size=100_000
):
    """Interpolate SDF samples onto a resolution^3 grid by inverse-distance weighting of the k nearest samples."""

    points = np.asarray(points, dtype=np.float32)
    sdf_values = np.asarray(sdf_values, dtype=np.float32).reshape(-1)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(
            f"points must have shape [N, 3], got: {points.shape}"
        )

    if len(points) != len(sdf_values):
        raise ValueError(
            f"points and sdf_values have different lengths: "
            f"{len(points)} vs. {len(sdf_values)}"
        )

    valid = (
        np.isfinite(points).all(axis=1)
        & np.isfinite(sdf_values)
    )

    points = points[valid]
    sdf_values = sdf_values[valid]

    if len(points) == 0:
        raise ValueError("No valid SDF samples.")

    tree = cKDTree(points)

    coordinates = np.linspace(
        -1.0,
        1.0,
        resolution,
        dtype=np.float32
    )

    x, y, z = np.meshgrid(
        coordinates,
        coordinates,
        coordinates,
        indexing="ij"
    )

    grid_points = np.column_stack([
        x.reshape(-1),
        y.reshape(-1),
        z.reshape(-1)
    ])

    interpolated_sdf = np.empty(
        len(grid_points),
        dtype=np.float32
    )

    k_neighbors = min(k_neighbors, len(points))

    for start in range(0, len(grid_points), chunk_size):
        end = min(start + chunk_size, len(grid_points))

        query_points = grid_points[start:end]

        distances, indices = tree.query(
            query_points,
            k=k_neighbors,
            workers=1
        )

        #Special case: only one neighbour.
        if k_neighbors == 1:
            interpolated_sdf[start:end] = sdf_values[indices]
            continue

        #If a grid point coincides with a sample:
        exact_match = distances[:, 0] < 1e-10

        weights = 1.0 / np.maximum(
            distances,
            1e-8
        ) ** 2

        neighbor_sdf = sdf_values[indices]

        values = np.sum(
            weights * neighbor_sdf,
            axis=1
        ) / np.sum(
            weights,
            axis=1
        )

        values[exact_match] = neighbor_sdf[
            exact_match,
            0
        ]

        interpolated_sdf[start:end] = values

    sdf_grid = interpolated_sdf.reshape(
        resolution,
        resolution,
        resolution
    )

    return sdf_grid

def number_from_filename(path):
    """Return the set number at the end of a points/SDF file name."""

    match = re.search(r"_(\d+)\.npy$", path.name)

    if match is None:
        raise ValueError(
            f"No set number found in the file name: {path.name}"
        )

    return int(match.group(1))


def load_all_sdf_sets(sample_folder, n_points=8192):
    """Load all point and SDF sets of a sample and concatenate them."""

    sample_folder = Path(sample_folder)

    sdf_paths = sorted(
        sample_folder.glob(f"sdf2_{n_points}_*.npy"),
        key=number_from_filename
    )

    if not sdf_paths:
        raise FileNotFoundError(
            f"No SDF files found in: {sample_folder}"
        )

    points_list = []
    sdf_list = []

    for sdf_path in sdf_paths:
        set_index = number_from_filename(sdf_path)

        points_path = sample_folder / (
            f"points2_{n_points}_{set_index}.npy"
        )

        if not points_path.is_file():
            raise FileNotFoundError(
                f"Matching point file missing:\n{points_path}"
            )

        points = load_npy_checked(points_path)
        sdf = load_npy_checked(sdf_path)

        #Expected: points [8192, 3], sdf [8192].
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(
                f"Unexpected point shape in {points_path}: "
                f"{points.shape}"
            )

        if sdf.ndim != 1:
            raise ValueError(
                f"Unexpected SDF shape in {sdf_path}: "
                f"{sdf.shape}"
            )

        if len(points) != len(sdf):
            raise ValueError(
                f"Points and SDF have different lengths "
                f"for set {set_index}: "
                f"{len(points)} vs. {len(sdf)}"
            )

        points_list.append(points.astype(np.float32))
        sdf_list.append(sdf.astype(np.float32))

    #[n_sets, 8192, 3] -> [n_sets * 8192, 3].
    all_points = np.concatenate(points_list, axis=0)

    #[n_sets, 8192] -> [n_sets * 8192].
    all_sdf = np.concatenate(sdf_list, axis=0)

    return all_points, all_sdf

def improve_sdf_samples_until_good(
    sample_folder,
    n_points=8192,
    n_sets=4,
    tau=0.1,
    voxel_goal=0.98,
    max_attempts=10,
    screen_resolution=32,
    final_resolution=64
):
    """Reconstruct the shape from its SDF samples and draw new samples until the voxel score reaches voxel_goal."""

    sample_folder = Path(sample_folder)
    voxel_score = float("-inf")
    side_score = float("nan")

    stl_path = sorted(
        sample_folder.glob("asteroid*.stl")
    )[0]

    if not stl_path:
        print(f"No STL found: {sample_folder}")
        return False, voxel_score

    radius = parse_radius_from_stl(stl_path)

    mesh = load_normalized_mesh(
        stl_path,
        radius
    )

    query = trimesh.proximity.ProximityQuery(mesh)

    try:
        all_points, all_sdf = load_all_sdf_sets(
            sample_folder,
            n_points=n_points
        )

    except (FileNotFoundError, ValueError) as exc:
        print(
            f"Damaged or missing SDF samples in {sample_folder}: {exc}. "
            "Generating new samples.",
            flush=True
        )

        all_points, all_sdf = sample_multiple_sdf_sets_from_loaded_mesh2(
            mesh=mesh,
            n_sets=n_sets,
            n_points=n_points,
            tau=tau,
            grid_extent=1.1,
            query=query
        )

    all_points = all_points.reshape(-1,n_points,3)

    all_sdf = all_sdf.reshape(-1,n_points)

    all_points = all_points[:n_sets]
    all_sdf = all_sdf[:n_sets]

    temp_stl = sample_folder / "_temporary_reconstruction.stl"

    for attempt in range(max_attempts):
        points_flat = all_points.reshape(-1, 3)
        sdf_flat = all_sdf.reshape(-1)

        sdf_grid_small = sdf_samples_to_grid(
            points=points_flat,
            sdf_values=sdf_flat,
            resolution=screen_resolution,
            k_neighbors=4
        )

        mesh_small = sdf_to_stl(
            sdf=sdf_grid_small,
            out_path=temp_stl,
            radius=radius
        )

        if mesh_small is None:
            rough_score = 0.0
        else:
            vox_small, _ = compare_stl_files(
                stl_path,
                temp_stl,
                voxel_resolution=32,
                projection_resolution=64,
                per_axis_normalization=False
            )

            rough_score = vox_small.get(
                "voxel_score",
                0.0
            )
        print(
            f"{sample_folder.name} | "
            f"{sample_folder.parent.name} | "
            f"attempt {attempt + 1}/{max_attempts} | "
            f"rough score: {rough_score:.4f}"
        )

        if rough_score < 0.90:
            all_points, all_sdf = (
                sample_multiple_sdf_sets_from_loaded_mesh2(
                    mesh=mesh,
                    n_sets=n_sets,
                    n_points=n_points,
                    tau=tau,
                    grid_extent=1.1,
                    query=query
                )
            )

            continue

        sdf_grid_final = sdf_samples_to_grid(
            points=points_flat,
            sdf_values=sdf_flat,
            resolution=final_resolution,
            k_neighbors=8
        )

        mesh_final = sdf_to_stl(
            sdf=sdf_grid_final,
            out_path=temp_stl,
            radius=radius
        )

        if mesh_final is None:
            voxel_score = 0.0
            side_score = 0.0
        else:
            vox, side = compare_stl_files(
                stl_path,
                temp_stl,
                voxel_resolution=64,
                projection_resolution=128,
                per_axis_normalization=False
            )

            voxel_score = vox.get(
                "voxel_score",
                0.0
            )

            side_score = side.get(
                "mean_boundary_similarity",
                0.0
            )


        if voxel_score >= voxel_goal:
            for k in range(n_sets):
                np.save(
                    sample_folder / f"points2_{n_points}_{k}.npy",
                    all_points[k]
                )

                np.save(
                    sample_folder / f"sdf2_{n_points}_{k}.npy",
                    all_sdf[k]
                )

            if temp_stl.exists():
                temp_stl.unlink()

            return True, voxel_score

        all_points, all_sdf = (
            sample_multiple_sdf_sets_from_loaded_mesh2(
                mesh=mesh,
                n_sets=n_sets,
                n_points=n_points,
                tau=tau,
                grid_extent=1.1,
                query=query
            )
        )

    if temp_stl.exists():
        temp_stl.unlink()

    print(f"No sufficient score after {max_attempts} attempts: {sample_folder}")

    if DELETE_FAILED:
        shutil.rmtree(sample_folder)
        print(f"Deleted folder: {sample_folder}")

    return False, voxel_score

def process_sample_folder(folder):
    """Check and improve the SDF samples of one sample folder; an error counts as a failure."""
    try:
        return improve_sdf_samples_until_good(
            folder,
            n_points=8192*4,
            n_sets=4,
            tau=0.1,
            voxel_goal=0.999,
            max_attempts=10,
            screen_resolution=32,
            final_resolution=64
        )

    except Exception as exc:
        print(
            f"Error in {folder}: {type(exc).__name__}: {exc}",
            flush=True
        )

        return False, 0.0

def load_npy_checked(path):
    """Load an .npy file with a clear error if it is missing, empty or damaged."""

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"File missing: {path}")

    if path.stat().st_size == 0:
        raise ValueError(f"Empty NPY file: {path}")

    try:
        return np.load(path)

    except (EOFError, ValueError, OSError) as exc:
        raise ValueError(
            f"Damaged or incomplete NPY file: {path}"
        ) from exc


PROJECT_ROOT = Path(__file__).resolve().parents[1]

folders = sorted(
    [
        folder
        for folder in PROJECT_ROOT.glob(
            "data/dataset/batch1/sample1"
        )
        if get_batch_number(folder) > 0 and get_batch_number(folder) < 2
    ],
    key=lambda folder: (
        get_batch_number(folder),
        int(folder.name.replace("sample", ""))
    )
)

workers = min(
    64,
    os.cpu_count() or 1
)

with ProcessPoolExecutor(
    max_workers=workers
) as executor:
    for folder, result in zip(
        folders,
        executor.map(process_sample_folder, folders)
    ):
        success, score = result
        print(folder, success, score)
