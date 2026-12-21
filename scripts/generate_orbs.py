"""Generate batches of random spheres and ellipsoids, scaled to the challenge frame."""

from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lightcurve_fips.data.generatedata import cylinder_radius_about_z


def rotate_and_normalize_height(mesh, rng):
    """Apply a random rotation, scale the mesh to span z = [-1, 1], remove unused vertices and check the height."""

    mesh = mesh.copy()

    #Apply a uniformly distributed random rotation.
    rotation = Rotation.random(
        random_state=rng
    )

    transform = np.eye(4)
    transform[:3, :3] = rotation.as_matrix()

    mesh.apply_transform(transform)

    #Center along z after the rotation.
    z_min = mesh.vertices[:, 2].min()
    z_max = mesh.vertices[:, 2].max()

    z_center = 0.5 * (z_min + z_max)

    mesh.apply_translation(
        [0.0, 0.0, -z_center]
    )

    #Scale uniformly to the height 2.
    current_height = (
        mesh.vertices[:, 2].max()
        - mesh.vertices[:, 2].min()
    )

    if current_height <= 0:
        raise ValueError("Invalid height of the mesh.")

    scale = 2.0 / current_height

    mesh.apply_scale(scale)

    mesh.remove_unreferenced_vertices()

    trimesh.repair.fix_normals(
        mesh,
        multibody=True,
    )

    #Check the result.
    assert np.isclose(
        mesh.vertices[:, 2].min(),
        -1.0,
        atol=1e-6,
    )

    assert np.isclose(
        mesh.vertices[:, 2].max(),
        1.0,
        atol=1e-6,
    )

    return mesh


def save_mesh_with_radius(mesh, sample_dir):
    """Compute the final mesh radius and save it in the STL filename."""

    radius = cylinder_radius_about_z(mesh)

    stl_path = sample_dir / (
        f"asteroid_radius{radius:.12f}.stl"
    )

    mesh.export(stl_path)

    return stl_path, radius

def create_random_ellipsoid(
    rng,
    axes=(1.4, 0.8, 1.1),
    subdivisions=4,
):
    """Create a randomly rotated ellipsoid with height normalized to [-1, 1]."""

    a, b, c = axes

    if a <= 0 or b <= 0 or c <= 0:
        raise ValueError(
            "All ellipsoid semi-axes must be positive."
        )

    mesh = trimesh.creation.icosphere(
        subdivisions=subdivisions,
        radius=1.0,
    )

    #Scale each axis independently: sphere -> ellipsoid.
    mesh.vertices[:, 0] *= a
    mesh.vertices[:, 1] *= b
    mesh.vertices[:, 2] *= c

    trimesh.repair.fix_normals(
        mesh,
        multibody=True,
    )

    mesh = rotate_and_normalize_height(
        mesh,
        rng,
    )

    return mesh

def create_random_sphere(rng, subdivisions=4):
    """Create a sphere with its height normalized to [-1, 1]."""

    #Create unit sphere with its center at the origin.
    sphere = trimesh.creation.icosphere(
        subdivisions=subdivisions,
        radius=1.0,
    )

    sphere = rotate_and_normalize_height(
        sphere,
        rng,
    )

    return sphere

def generate_shape_batch(
    dataset_dir,
    batch_id,
    n_samples,
    shape_type,
    seed=42,
):
    """Generate and save a batch of random sphere or ellipsoid meshes."""

    rng = np.random.default_rng(seed)

    batch_dir = Path(dataset_dir) / f"batch{batch_id}"
    batch_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for i in range(n_samples):
        sample_dir = batch_dir / f"sample{i}"
        sample_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        if shape_type == "sphere":
            mesh = create_random_sphere(
                rng,
                subdivisions=4,
            )

        elif shape_type == "ellipsoid":
            #Random semi-axes before the rotation and the height normalization.
            axes = rng.uniform(
                low=0.5,
                high=1.8,
                size=3,
            )

            mesh = create_random_ellipsoid(
                rng,
                axes=axes,
                subdivisions=4,
            )

        else:
            raise ValueError(
                f"Unknown shape_type: {shape_type}"
            )

        stl_path, radius = save_mesh_with_radius(
            mesh,
            sample_dir,
        )

        print(
            f"{sample_dir.name}: "
            f"type={shape_type}, "
            f"radius={radius:.8f}, "
            f"watertight={mesh.is_watertight}, "
            f"file={stl_path.name}"
        )

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = PROJECT_ROOT / "data" / "dataset"

#Sample 100 random spheres.
generate_shape_batch(
    dataset_dir=DATASET_DIR,
    batch_id=104,
    n_samples=100,
    shape_type="sphere",
    seed=42,
)

#Sample 100 random ellipsoids.
generate_shape_batch(
    dataset_dir=DATASET_DIR,
    batch_id=105,
    n_samples=100,
    shape_type="ellipsoid",
    seed=43,
)
