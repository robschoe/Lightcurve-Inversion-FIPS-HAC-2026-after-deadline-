"""Generate batches of bone-like asteroids (two lobes joined by a capsule), scaled to the challenge frame."""

from pathlib import Path

import numpy as np
import trimesh

from skimage import measure
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lightcurve_fips.data.generatedata import cylinder_radius_about_z, rotate_and_normalize_height


def sdf_sphere(points, center, radius):
    """Signed Distance of a sphere."""
    return np.linalg.norm(points - center, axis=-1) - radius


def sdf_ellipsoid(points, center, axes):
    """Approximation of Signed Distance of a ellipsoid."""
    a, b, c = axes

    q = points - center

    normalized_radius = np.sqrt(
        (q[..., 0] / a) ** 2
        + (q[..., 1] / b) ** 2
        + (q[..., 2] / c) ** 2
    )

    return (normalized_radius - 1.0) * min(a, b, c)


def sdf_capsule_x(points, x_start, x_end, radius):
    """SDF of a capsule, consisting of two orbs connected by a cylinder."""
    p = points.copy()

    #Determine next point on line segment.
    x_clamped = np.clip(
        p[..., 0],
        x_start,
        x_end,
    )

    closest = np.zeros_like(p)
    closest[..., 0] = x_clamped

    return np.linalg.norm(
        p - closest,
        axis=-1,
    ) - radius


def smooth_union(sdf_a, sdf_b, k=0.15):
    """Compute a smooth union of two implicit SDF shapes."""

    h = np.clip(
        0.5 + 0.5 * (sdf_b - sdf_a) / k,
        0.0,
        1.0,
    )

    return (
        sdf_b * (1.0 - h)
        + sdf_a * h
        - k * h * (1.0 - h)
    )


def sdf_bone_asteroid(points, rng):
    """Create the SDF of a bone-, dumbbell- or contact-binary-like shape with two lobes, a bridge and small bumps."""

    #Random positions of the lobes.
    left_center = np.array([
        rng.uniform(-0.95, -0.65),
        rng.uniform(-0.10, 0.10),
        rng.uniform(-0.10, 0.10),
    ])

    right_center = np.array([
        rng.uniform(0.65, 0.95),
        rng.uniform(-0.10, 0.10),
        rng.uniform(-0.10, 0.10),
    ])

    #Different ellipsoid axes for both ends.
    left_axes = np.array([
        rng.uniform(0.45, 0.75),
        rng.uniform(0.35, 0.65),
        rng.uniform(0.35, 0.65),
    ])

    right_axes = np.array([
        rng.uniform(0.45, 0.80),
        rng.uniform(0.35, 0.65),
        rng.uniform(0.35, 0.65),
    ])

    #Lobes.
    sdf_left = sdf_ellipsoid(
        points,
        center=left_center,
        axes=left_axes,
    )

    sdf_right = sdf_ellipsoid(
        points,
        center=right_center,
        axes=right_axes,
    )

    #Connection between the lobes.
    neck_radius = rng.uniform(0.22, 0.42)

    sdf_neck = sdf_capsule_x(
        points,
        x_start=left_center[0],
        x_end=right_center[0],
        radius=neck_radius,
    )

    #Add the left lobe and the bridge first, then the right lobe.
    sdf = smooth_union(
        sdf_left,
        sdf_neck,
        k=0.12,
    )

    sdf = smooth_union(
        sdf,
        sdf_right,
        k=0.12,
    )

    #Small secondary lobe for an asymmetric, asteroid-like shape.
    if rng.random() < 0.7:
        bump_center = np.array([
            rng.uniform(-0.4, 0.4),
            rng.uniform(-0.45, 0.45),
            rng.uniform(-0.35, 0.35),
        ])

        bump_radius = rng.uniform(0.10, 0.25)

        sdf_bump = sdf_sphere(
            points,
            center=bump_center,
            radius=bump_radius,
        )

        sdf = smooth_union(
            sdf,
            sdf_bump,
            k=0.08,
        )

    return sdf


def implicit_sdf_to_mesh(
    sdf_function,
    rng,
    resolution=128,
    grid_extent=2.0,
):
    """Extract a mesh from an SDF function on [-grid_extent, grid_extent]^3, which must be positive on all borders."""

    coords = np.linspace(
        -grid_extent,
        grid_extent,
        resolution,
        dtype=np.float32,
    )

    X, Y, Z = np.meshgrid(
        coords,
        coords,
        coords,
        indexing="ij",
    )

    points = np.stack(
        [X, Y, Z],
        axis=-1,
    )

    sdf = sdf_function(
        points,
        rng,
    ).astype(np.float32)

    #Check that the surface lies inside the grid.
    boundary = np.concatenate([
        sdf[0, :, :].ravel(),
        sdf[-1, :, :].ravel(),
        sdf[:, 0, :].ravel(),
        sdf[:, -1, :].ravel(),
        sdf[:, :, 0].ravel(),
        sdf[:, :, -1].ravel(),
    ])

    if np.any(boundary <= 0.0):
        raise ValueError(
            "The shape touches the border of the implicit grid. "
            "Increase grid_extent."
        )

    voxel_size = (
        2.0 * grid_extent
    ) / (resolution - 1)

    vertices, faces, normals, values = measure.marching_cubes(
        sdf,
        level=0.0,
        spacing=(
            voxel_size,
            voxel_size,
            voxel_size,
        ),
    )

    #marching_cubes starts at coordinate 0.
    vertices += np.array([
        -grid_extent,
        -grid_extent,
        -grid_extent,
    ])

    mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        process=True,
    )

    mesh.update_faces(mesh.unique_faces())
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()

    trimesh.repair.fix_normals(
        mesh,
        multibody=True,
    )

    return mesh


def create_bone_asteroid(rng, resolution=64):
    """Create a bone-shaped asteroid mesh from an implicit SDF."""

    mesh = implicit_sdf_to_mesh(
        sdf_function=sdf_bone_asteroid,
        rng=rng,
        resolution=resolution,
        grid_extent=2.0,
    )

    mesh = rotate_and_normalize_height(
        mesh,
        rng,
    )

    return mesh


def save_bone_asteroid_batch(
    dataset_dir,
    batch_id,
    n_samples,
):
    """Generate and save a batch of bone-shaped asteroids as batchX/sampleY/asteroid_radiusR.stl."""

    dataset_dir = Path(dataset_dir)

    batch_dir = dataset_dir / f"batch{batch_id}"
    batch_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    rng = np.random.default_rng()

    for i in range(n_samples):
        sample_dir = batch_dir / f"sample{i}"
        sample_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        mesh = create_bone_asteroid(
            rng,
            resolution=64,
        )

        radius = cylinder_radius_about_z(mesh)

        z_min = mesh.vertices[:, 2].min()
        z_max = mesh.vertices[:, 2].max()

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
                f"Warning: sample{i} is not watertight."
            )

        stl_path = sample_dir / (
            f"asteroid_radius{radius:.12f}.stl"
        )

        mesh.export(stl_path)

        print(
            f"{sample_dir.name} | "
            f"radius={radius:.8f} | "
            f"faces={len(mesh.faces)} | "
            f"watertight={mesh.is_watertight}"
        )

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for x in range (10):
    save_bone_asteroid_batch(
        dataset_dir=PROJECT_ROOT / "data" / "dataset",
        batch_id=132+x,
        n_samples=1000,
    )
