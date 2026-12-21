"""Generate a batch of randomly rotated cubes, scaled to the challenge frame."""

from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lightcurve_fips.data.generatedata import cylinder_radius_about_z


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "data" / "dataset"

BATCH_ID = 103
N_SAMPLES = 1000
SEED = 42


def create_random_rotated_cube(rng: np.random.Generator) -> trimesh.Trimesh:
    """Create a randomly rotated cube and uniformly scale its height to [-1, 1]."""

    #Create a unit cube centered at the origin.
    mesh = trimesh.creation.box(
        extents=(1.0, 1.0, 1.0)
    )

    #Apply uniformly distributed rotation.
    rotation = Rotation.random(
        random_state=rng
    )

    transform = np.eye(4)
    transform[:3, :3] = rotation.as_matrix()

    mesh.apply_transform(transform)

    #Center rotated cube.
    z_min = mesh.vertices[:, 2].min()
    z_max = mesh.vertices[:, 2].max()

    z_center = 0.5 * (z_min + z_max)

    mesh.apply_translation(
        [0.0, 0.0, -z_center]
    )

    #Check height of cube, expected is the total height 2.
    z_height = (
        mesh.vertices[:, 2].max()
        - mesh.vertices[:, 2].min()
    )

    if z_height <= 0:
        raise ValueError("Invalid cube height.")

    #Scale to wanted height.
    scale = 2.0 / z_height
    mesh.apply_scale(scale)

    #Remove unused vertices.
    mesh.remove_unreferenced_vertices()

    trimesh.repair.fix_normals(
        mesh,
        multibody=True,
    )

    return mesh


def main():
    """Generate a batch of randomly rotated and height-normalized cubes."""

    rng = np.random.default_rng(SEED)

    batch_dir = DATASET_DIR / f"batch{BATCH_ID}"
    batch_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for sample_index in range(N_SAMPLES):
        sample_dir = batch_dir / f"sample{sample_index}"
        sample_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        mesh = create_random_rotated_cube(rng)

        #Measure the radius of the final rotated and normalized cube.
        radius = cylinder_radius_about_z(mesh)

        #Verify the expected coordinate normalization.
        z_min = mesh.vertices[:, 2].min()
        z_max = mesh.vertices[:, 2].max()

        assert np.isclose(
            z_min,
            -1.0,
            atol=1e-6,
        ), f"z_min is not -1 but {z_min}"

        assert np.isclose(
            z_max,
            1.0,
            atol=1e-6,
        ), f"z_max is not +1 but {z_max}"

        assert mesh.is_watertight, (
            f"Cube in {sample_dir} is not watertight."
        )

        #No scientific notation, since the radius regex only reads plain decimal numbers.
        #12 decimal places are precise enough for the file name.
        stl_name = f"asteroid_radius{radius:.12f}.stl"
        stl_path = sample_dir / stl_name

        mesh.export(stl_path)

        print(
            f"{sample_dir.name}: "
            f"radius={radius:.12f}, "
            f"z=[{z_min:.6f}, {z_max:.6f}], "
            f"watertight={mesh.is_watertight}"
        )

    print(f"\nFinished: generated {N_SAMPLES} cubes in {batch_dir}")


if __name__ == "__main__":
    main()
