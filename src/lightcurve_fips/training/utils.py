import trimesh
import numpy as np
from pathlib import Path
import torch
from skimage import measure
import re

R_max = 6

def parse_radius_from_stl(stl_path):
    """Read the radius from the radius<value> part of an STL file name."""

    m = re.search(r"radius([0-9]+(?:\.[0-9]+)?)", stl_path.name)

    if m is None:
        raise ValueError(f"Could not parse radius from {stl_path.name}")

    return float(m.group(1))

def positional_encoding(points, num_freqs=6):
    """Return the points with sine and cosine of them at num_freqs frequencies."""

    enc = [points]

    for i in range(num_freqs):
        freq = 2.0 ** i
        enc.append(torch.sin(freq * torch.pi * points))
        enc.append(torch.cos(freq * torch.pi * points))

    return torch.cat(enc, dim=-1)

def reconstruct_sdf(model, lc, radius, grid_extent=1.1, res=128, chunk=200000, device=None):
    """Evaluate the network on a res^3 grid over [-grid_extent, grid_extent]^3 and return the SDF grid."""

    if device is None:
        device = next(model.parameters()).device

    model.eval()

    if not torch.is_tensor(radius):
        radius = torch.tensor([radius], dtype=torch.float32, device=device)
    else:
        radius = radius.to(device)
        if radius.dim() == 0:
            radius = radius.unsqueeze(0)

    radius = radius.reshape(-1)

    if lc.shape[0] != 1:
        raise ValueError(
            f"Expected batchsize 1, got: {lc.shape[0]}"
        )

    if radius.numel() != 1:
        raise ValueError(
            f"Expected a radius, got: {radius.shape}"
        )

    lc = lc.to(device)

    coords = torch.linspace(-grid_extent, grid_extent, res, device=device, dtype=torch.float32,)

    X, Y, Z = torch.meshgrid(
        coords, coords, coords,
        indexing="ij"
    )

    grid_points = torch.stack([X, Y, Z], dim=-1)
    grid_points = grid_points.reshape(-1, 3)

    was_training = model.training
    model.eval()
    try:
        sdf_values = []
        with torch.inference_mode():
            for start in range(0, len(grid_points), chunk):
                points = grid_points[start:start + chunk].unsqueeze(0)

                sdf = model(lc, points, radius)

                sdf_values.append(sdf.squeeze(0).float().cpu())

        sdf_grid = torch.cat(sdf_values, dim=0)
        sdf_grid = sdf_grid.reshape(res, res, res).numpy()

        return sdf_grid
    finally:
        model.train(was_training)

def sdf_to_stl(
    sdf,
    out_path,
    radius,
    grid_extent=1.1,
    padding_voxels=2,
    keep_largest_component=True,
    try_fill_holes=True,
    outside_positive=None,
):
    """Extract the zero level set of an SDF grid as mesh in the challenge frame, repair it and save it as STL."""

    if torch.is_tensor(sdf):
        sdf = sdf.detach().cpu().numpy()

    sdf = np.asarray(sdf, dtype=np.float32)

    if torch.is_tensor(radius):
        radius = radius.detach().cpu().item()

    radius = float(radius)

    if sdf.ndim != 3:
        raise ValueError(
            f"Expected SDF shape [res, res, res], got {sdf.shape}"
        )

    if not np.isfinite(sdf).all():
        raise ValueError("SDF contains NaN or Inf values.")

    if not (
        sdf.shape[0] == sdf.shape[1] == sdf.shape[2]
    ):
        raise ValueError(
            f"Expected a cubic SDF grid, got {sdf.shape}"
        )

    res = sdf.shape[0]

    if res < 2:
        raise ValueError(
            "SDF resolution must be at least 2."
        )

    if not (
        float(sdf.min()) <= 0.0 <= float(sdf.max())
    ):
        print(
            "Warning: SDF does not cross zero. "
            f"min={sdf.min():.6f}, max={sdf.max():.6f}"
        )
        return None

    boundary_values = np.concatenate([
        sdf[0, :, :].ravel(),
        sdf[-1, :, :].ravel(),
        sdf[:, 0, :].ravel(),
        sdf[:, -1, :].ravel(),
        sdf[:, :, 0].ravel(),
        sdf[:, :, -1].ravel(),
    ])

    if outside_positive is None:
        outside_positive = np.median(boundary_values) >= 0.0

    #Use a sufficiently large constant SDF value outside the original grid.
    max_abs_sdf = float(np.max(np.abs(sdf)))

    outside_value = max(
        2.0 * max_abs_sdf,
        1.0,
    )

    if not outside_positive:
        outside_value = -outside_value

    sdf_padded = np.pad(
        sdf,
        pad_width=padding_voxels,
        mode="constant",
        constant_values=outside_value
    )

    if not (
        float(sdf_padded.min()) <= 0.0 <= float(sdf_padded.max())
    ):
        print(
            "Warning: padded SDF does not cross zero."
        )
        return None

    voxel_size = (2.0 * grid_extent) / (res - 1)

    try:
        verts, faces, normals, values = measure.marching_cubes(
            sdf_padded,
            level=0.0,
            spacing=(
                voxel_size,
                voxel_size,
                voxel_size,
            ),
        )

    except ValueError as exc:
        print(f"Marching Cubes failed: {exc}")
        return None

    grid_origin = -grid_extent - padding_voxels * voxel_size

    verts += grid_origin

    verts[:, 0] *= radius
    verts[:, 1] *= radius

    mesh = trimesh.Trimesh(
        vertices=verts,
        faces=faces,
        process=True
    )

    mesh.update_faces(mesh.unique_faces())
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()

    if keep_largest_component:
        components = mesh.split(
            only_watertight=False
        )

        if len(components) > 1:
            mesh = max(
                components,
                key=lambda component: component.area
            )

    if try_fill_holes and not mesh.is_watertight:
        trimesh.repair.fill_holes(mesh)

    trimesh.repair.fix_normals(
        mesh,
        multibody=True
    )

    out_path = Path(out_path)
    out_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    mesh.export(out_path)

    return mesh

def stl_to_voxels(stl_path, resolution=64, R_max=5.313693321295838):
    """Voxelize a filled STL mesh into a resolution^3 grid over x, y in [-R_max, R_max] and z in [-1, 1]."""

    mesh = trimesh.load(stl_path)

    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate([
            geom for geom in mesh.geometry.values()
        ])

    grid = np.zeros((resolution, resolution, resolution), dtype=np.float32)

    vertices = mesh.vertices.copy()

    x_min, x_max = -R_max, R_max
    y_min, y_max = -R_max, R_max
    z_min, z_max = -1.0, 1.0

    pitch_x = (x_max - x_min) / resolution
    pitch_y = (y_max - y_min) / resolution
    pitch_z = (z_max - z_min) / resolution

    pitch = min(pitch_x, pitch_y, pitch_z)

    voxelized = mesh.voxelized(pitch=pitch).fill()
    points = voxelized.points

    ix = ((points[:,0] - x_min) / (x_max - x_min) * resolution).astype(int)
    iy = ((points[:,1] - y_min) / (y_max - y_min) * resolution).astype(int)
    iz = ((points[:,2] - z_min) / (z_max - z_min) * resolution).astype(int)

    valid = (
        (ix >= 0) & (ix < resolution) &
        (iy >= 0) & (iy < resolution) &
        (iz >= 0) & (iz < resolution)
    )

    grid[ix[valid], iy[valid], iz[valid]] = 1.0

    return grid

def voxels_to_stl(voxels, out_path, threshold=0.5, R_max=5.313693321295838):
    """Extract a mesh from a voxel grid with marching cubes and save it as STL."""

    verts, faces, normals, values = measure.marching_cubes(voxels, level=threshold)

    res = voxels.shape[0]

    #Index space -> coordinates.
    verts[:,0] = verts[:,0] / (res - 1) * (2 * R_max) - R_max
    verts[:,1] = verts[:,1] / (res - 1) * (2 * R_max) - R_max
    verts[:,2] = verts[:,2] / (res - 1) * 2.0 - 1.0

    mesh = trimesh.Trimesh(vertices=verts, faces=faces)
    mesh.export(out_path)

def stl_to_sdf_grid(stl_path, radius, resolution=128, tau=0.1):
    """Return the truncated SDF of an STL mesh on a regular grid in normalized coordinates."""

    mesh = trimesh.load(stl_path)

    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(list(mesh.geometry.values()))

    mesh = mesh.copy()

    #Normalize z to [-1, 1].
    z_min = mesh.vertices[:, 2].min()
    z_max = mesh.vertices[:, 2].max()
    mesh.vertices[:, 2] = 2 * (mesh.vertices[:, 2] - z_min) / (z_max - z_min) - 1

    #Divide x and y by the radius.
    mesh.vertices[:, 0] /= radius
    mesh.vertices[:, 1] /= radius

    coords = np.linspace(-1, 1, resolution, dtype=np.float32)

    X, Y, Z = np.meshgrid(coords, coords, coords, indexing="ij")

    points = np.stack(
        [X.ravel(), Y.ravel(), Z.ravel()],
        axis=1
    )

    sdf = signed_distance_chunked(mesh, points)

    sdf = np.clip(sdf, -tau, tau)
    sdf = sdf / tau

    sdf = sdf.reshape(resolution, resolution, resolution).astype(np.float32)

    return sdf

def dice_loss(pred_logits, target, eps=1e-6):
    """Return the mean Dice loss of voxel logits against a binary target."""

    pred = torch.sigmoid(pred_logits)

    pred = pred.view(pred.shape[0], -1)
    target = target.view(target.shape[0], -1)

    intersection = (pred * target).sum(dim=1)
    union = pred.sum(dim=1) + target.sum(dim=1)

    dice = 1 - (2 * intersection + eps) / (union + eps)

    return dice.mean()

def cylinder_mask(resolution, radius, device):
    """Return a mask of the voxels inside the cylinder of the given radius."""

    batch_size = radius.shape[0]

    xy = torch.linspace(-R_max, R_max, resolution, device=device)
    z = torch.linspace(-1, 1, resolution, device=device)

    x, y, z = torch.meshgrid(xy, xy, z, indexing="ij")

    r_grid = (x**2 + y**2).unsqueeze(0)

    radius = radius.view(batch_size, 1, 1, 1)

    mask = r_grid <= radius**2

    return mask.float()

def fourier_encoding(x, num_freqs=4):
    """Return x with sine and cosine of it at num_freqs frequencies."""

    enc = [x]

    for i in range(num_freqs):
        freq = 2.0 ** i
        enc.append(torch.sin(freq * torch.pi * x))
        enc.append(torch.cos(freq * torch.pi * x))

    return torch.cat(enc, dim=-1)

def enforce_mesh_coordinate_convention(mesh, target_radius):
    """Scale a mesh to z from -1 to 1 and a largest distance from the z-axis of target_radius."""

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

    #Scale x/y so that the largest radial distance equals target_radius.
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

    #Center and scale z so that the mesh spans exactly [-1, 1].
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

    #Repair normals after geometric transformations.
    trimesh.repair.fix_normals(
        mesh,
        multibody=True,
    )

    return mesh
