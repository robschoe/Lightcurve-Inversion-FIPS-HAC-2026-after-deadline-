import trimesh
import numpy as np
import pandas as pd
from pathlib import Path
import torch
from torch.utils.data import Dataset
import torch.nn as nn
from torch.utils.data import DataLoader
from skimage import measure
import re
import os
import time
import torch.nn.functional as F
import sys

from lightcurve_fips.models.lightcurve_encoder import LightcurveSDFNet
from lightcurve_fips.data.lightcurves import load_lightcurve
from lightcurve_fips.training.utils import (reconstruct_sdf,sdf_to_stl,parse_radius_from_stl)
from lightcurve_fips.evaluation.evaluate import evaluate_geometry

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

DATASET_DIR = PROJECT_ROOT / "data" / "secretasteroids"

STRETCH = True   # True, falls auf HAC 1-3 mit --enforce-convention besser
ASTEROID = 3
#The radius of the object that is to be reconstructed.
RADIUS = 0.88
PATH_TO_BINARY_LC = DATASET_DIR / "lightcurves" / f"Asteroid{ASTEROID:02d}_lightcurve_binary_blender.txt"      # Z. 37
PATH_TO_INTENSITY_LC = DATASET_DIR / "lightcurves" / f"Asteroid{ASTEROID:02d}_lightcurve_intensity_blender.txt" # Z. 38

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#Load trained model.
checkpoint = torch.load(CHECKPOINT_DIR/"best_by_voxel_score_G_blender.pth", map_location=device)

R_max = checkpoint["R_max"]

OUTPUT_STL = DATASET_DIR / "reconstructions"

GRID_EXTENT = 1.1

#Create model architecture stored in the checkpoint.
model = LightcurveSDFNet(
    num_cameras=checkpoint["num_cameras"],
    latent_dim=checkpoint["latent_dim"],
    num_freqs=checkpoint["num_freqs"],
).to(device)

model.load_state_dict({k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in checkpoint["model_state_dict"].items()})
model.eval()

#Load binary and intensity lightcurves.
lc_bin = load_lightcurve(PATH_TO_BINARY_LC)
lc_intens = load_lightcurve(PATH_TO_INTENSITY_LC)

lc = np.stack([lc_bin, lc_intens], axis=0)
lc = np.transpose(lc, (0, 2, 1))
lc = torch.tensor(lc, dtype=torch.float32,device=device).unsqueeze(0)

#Normalize radius for model.
radius_model = torch.tensor([RADIUS / R_max], dtype=torch.float32, device=device)

#Evaluate SDF on a regular 3D grid.
sdf = reconstruct_sdf(
    model=model,
    lc=lc,
    radius=radius_model,
    grid_extent=GRID_EXTENT,
    res=512,
    device=device,
)

#Extract the SDF zero level set and export it as STL.
mesh = sdf_to_stl(
    sdf=sdf,
    out_path=OUTPUT_STL / f"asteroid{ASTEROID:02d}_F_blender{'_stretched' if STRETCH else ''}.stl",
    radius=RADIUS,
    grid_extent=1.1,
)

def enforce_mesh_coordinate_convention(mesh, target_radius):
    if mesh is None:
        raise ValueError("Cannot normalize an empty mesh.")

    if len(mesh.vertices) == 0:
        raise ValueError("Cannot normalize a mesh without vertices.")

    if not np.isfinite(target_radius) or target_radius <= 0:
        raise ValueError(
            f"target_radius must be finite and positive, got {target_radius}."
        )

    mesh = mesh.copy()
    vertices = mesh.vertices.copy()

    # Scale x/y so that the largest radial distance equals target_radius.
    radial_distances = np.linalg.norm(
        vertices[:, :2],
        axis=1,
    )

    current_radius = float(radial_distances.max())

    if current_radius <= 1e-12:
        raise ValueError(
            "Cannot normalize x/y coordinates because mesh radius is zero."
        )

    xy_scale = target_radius / current_radius
    vertices[:, :2] *= xy_scale

    # Center and scale z so that the mesh spans exactly [-1, 1].
    z_min = float(vertices[:, 2].min())
    z_max = float(vertices[:, 2].max())
    z_height = z_max - z_min

    if z_height <= 1e-12:
        raise ValueError(
            "Cannot normalize z coordinates because mesh height is zero."
        )

    z_center = 0.5 * (z_min + z_max)

    vertices[:, 2] = (
        (vertices[:, 2] - z_center)
        * (2.0 / z_height)
    )

    mesh.vertices = vertices

    # Repair normals after geometric transformations.
    trimesh.repair.fix_normals(
        mesh,
        multibody=True,
    )

    return mesh

if mesh is None:
    print("No valid mesh could be extracted because the SDF does not cross zero.")
else:
    print(f"raw r_max/R: {np.linalg.norm(mesh.vertices[:, :2], axis=1).max() / RADIUS:.3f}, "
        f"raw half height: {np.ptp(mesh.vertices[:, 2]) / 2:.3f}")
    if STRETCH:
        mesh = enforce_mesh_coordinate_convention(mesh, target_radius=RADIUS)

    mesh.export(OUTPUT_STL / f"asteroid{ASTEROID:02d}_F_blender{'_stretched' if STRETCH else ''}.stl")

    final_radius = np.linalg.norm(
        mesh.vertices[:, :2],
        axis=1,
    ).max()

    z_min = mesh.vertices[:, 2].min()
    z_max = mesh.vertices[:, 2].max()

    print(f"Final radius: {final_radius:.12f}")
    print(f"Final z range: [{z_min:.12f}, {z_max:.12f}]")
    print(f"Watertight: {mesh.is_watertight}")
    print(f"Faces: {len(mesh.faces)}")