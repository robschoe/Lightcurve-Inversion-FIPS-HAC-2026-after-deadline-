"""Add craters and mountains to the shapes of existing batches and save them as new batches."""

from pathlib import Path

import numpy as np
import trimesh

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lightcurve_fips.data.generatepolygons import add_noise_and_craters
from lightcurve_fips.data.generatedata import cylinder_radius_about_z, rotate_and_normalize_height
import os

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "data" / "dataset"
DATASET_DIR.mkdir(parents=True, exist_ok=True)


rng = np.random.default_rng()

#The original batches are modified and saved as new batches.
for h in range(10):
    root = DATASET_DIR/f"batch{140+h}"
    root.mkdir(exist_ok=True)
    for g in range(1000):
        root1 = DATASET_DIR/f"batch{150+h}/sample{g}"
        root1.mkdir(parents=True,exist_ok=True)
        root2=DATASET_DIR/f"batch{140+h}/sample{g}"

        #Find and load the original STL object.
        files = list(root2.rglob("asteroid*.stl"))
        m = trimesh.load(root2/f"{os.path.basename(files[0])}")

        #Add craters and noise.
        mesh = add_noise_and_craters(m, noise_amp=0.03, noise_scale=0.1, n_craters=500, crater_max_radius=0.25, crater_max_depth=0.15)

        mesh = rotate_and_normalize_height(
            mesh,
            rng,
        )

        z_min = mesh.vertices[:, 2].min()
        z_max = mesh.vertices[:, 2].max()

        radius = cylinder_radius_about_z(mesh)

        #Check for correct z values.
        if not np.isclose(z_min, -1.0, atol=1e-5):
            raise RuntimeError(
                f"Wrong z_min: {z_min}"
            )

        if not np.isclose(z_max, 1.0, atol=1e-5):
            raise RuntimeError(
                f"Wrong z_max: {z_max}"
            )

        if not mesh.is_watertight:
            print(
                f"Warning: sample{g} is not watertight."
            )

        stl_path = root1 / (
            f"asteroid_radius{radius:.12f}.stl"
        )

        mesh.export(stl_path)

        print(
            f"{root1.name} | "
            f"radius={radius:.8f} | "
            f"faces={len(mesh.faces)} | "
            f"watertight={mesh.is_watertight}"
        )
