"""Generate randomly rotated copies of a public challenge object, scaled to the challenge frame."""

from pathlib import Path

import numpy as np
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lightcurve_fips.data.generatedata import cylinder_radius_about_z, rotate_and_normalize_height
from lightcurve_fips.data.datamodification import load_as_mesh


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "data" / "dataset"

BATCH_ID = 128
N_SAMPLES = 100
SEED = 42


def main():
    """Generate a batch of randomly rotated, height-normalized copies of a public object (here object 3)."""

    rng = np.random.default_rng()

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
        
        mesh = load_as_mesh(PROJECT_ROOT / "asteroid3_scaled_radius0.8782467278262304.stl")

        print(f"Faces before: {len(mesh.faces)}")

        #Reduce the mesh to 5000 faces.
        target_faces = 5000
        mesh = mesh.simplify_quadric_decimation(face_count=target_faces)

        print(f"Faces after: {len(mesh.faces)}")

        mesh = rotate_and_normalize_height(
            mesh,
            rng,
        )

        #Measure the radius of the final rotated and normalized mesh.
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
            f"Mesh in {sample_dir} is not watertight."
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

    print(f"\nFinished: generated {N_SAMPLES} meshes in {batch_dir}")


if __name__ == "__main__":
    main()
