import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

def sample_sdf_from_mesh(stl_path, radius, n_points=8192, tau=0.1):
    """Load a mesh in normalized coordinates and sample SDF query points from it."""

    mesh = load_normalized_mesh(stl_path, radius)

    return sample_sdf_from_loaded_mesh(
        mesh,
        n_points=n_points,
        tau=tau
    )

def stl_to_voxels_boundary(
    stl_path,
    resolution=32,
    R_max=5.313693321295838,
    boundary_value=1.0
):
    """Voxelize a filled STL mesh into a resolution^3 grid over x, y in [-R_max, R_max] and z in [-1, 1]."""

    mesh = trimesh.load(stl_path)

    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(list(mesh.geometry.values()))

    grid = np.zeros((resolution, resolution, resolution), dtype=np.float32)

    x_min, x_max = -R_max, R_max
    y_min, y_max = -R_max, R_max
    z_min, z_max = -1.0, 1.0

    pitch = 2.0 / resolution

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

def clean_mesh(mesh, area_epsilon=1e-12):
    """Remove non-finite vertices and degenerate faces from a copy of the mesh."""

    mesh = mesh.copy()

    finite_vertices = np.all(np.isfinite(mesh.vertices), axis=1)

    if not np.all(finite_vertices):
        valid_faces = np.all(finite_vertices[mesh.faces], axis=1)
        mesh.update_faces(valid_faces)
        mesh.remove_unreferenced_vertices()

    if hasattr(mesh, "unique_faces"):
        mesh.update_faces(mesh.unique_faces())
    elif hasattr(mesh, "remove_duplicate_faces"):
        mesh.remove_duplicate_faces()

    if hasattr(mesh, "nondegenerate_faces"):
        mesh.update_faces(mesh.nondegenerate_faces())
    elif hasattr(mesh, "remove_degenerate_faces"):
        mesh.remove_degenerate_faces()

    face_areas = mesh.area_faces
    valid_faces = np.isfinite(face_areas) & (face_areas > area_epsilon)

    mesh.update_faces(valid_faces)
    mesh.remove_unreferenced_vertices()

    try:
        mesh.merge_vertices()
    except Exception:
        pass

    if hasattr(mesh, "nondegenerate_faces"):
        mesh.update_faces(mesh.nondegenerate_faces())

    mesh.remove_unreferenced_vertices()

    try:
        trimesh.repair.fix_normals(mesh)
    except Exception:
        pass

    return mesh

def load_normalized_mesh(stl_path, radius):
    """Load and clean an STL mesh and divide its x and y coordinates by the radius."""

    mesh = trimesh.load(stl_path, force="mesh")

    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(
            list(mesh.geometry.values())
        )

    mesh = clean_mesh(mesh)

    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError(
            f"Mesh has no valid geometry after cleaning: {stl_path}"
        )

    if not np.isfinite(radius) or radius <= 0:
        raise ValueError(f"Invalid radius {radius} for {stl_path}")

    mesh.vertices[:, 0] /= radius
    mesh.vertices[:, 1] /= radius

    return mesh

def sample_sdf_from_loaded_mesh(
    mesh,
    n_points=8192,
    tau=0.1,
    query=None
):
    """Sample query points (70 % near the surface, 30 % uniform) with their truncated signed distances."""

    n_surface = int(0.7 * n_points)
    n_uniform = n_points - n_surface

    surface_points = mesh.sample(n_surface)

    near_surface = surface_points + np.random.normal(
        loc=0.0,
        scale=0.03,
        size=surface_points.shape
    )

    uniform = np.random.uniform(
        low=-1.0,
        high=1.0,
        size=(n_uniform, 3)
    )

    points = np.concatenate([near_surface, uniform], axis=0)
    points = np.clip(points, -1.0, 1.0)

    if query is None:
        query = trimesh.proximity.ProximityQuery(mesh)

    sdf = query.signed_distance(points)

    invalid = ~np.isfinite(sdf)

    if invalid.any():
        sdf[invalid] = tau

    sdf = np.clip(sdf, -tau, tau)
    sdf = sdf / tau

    return points.astype(np.float32), sdf.astype(np.float32)

def sample_multiple_sdf_sets_from_loaded_mesh(
    mesh,
    n_sets,
    n_points=8192,
    tau=0.1,
    query=None
):
    """Sample several sets of query points with their truncated signed distances."""

    if query is None:
        query = trimesh.proximity.ProximityQuery(mesh)

    n_surface = int(0.7 * n_points)
    n_uniform = n_points - n_surface

    all_points = []

    for _ in range(n_sets):
        surface_points = mesh.sample(n_surface)

        near_surface = surface_points + np.random.normal(
            scale=0.03,
            size=surface_points.shape
        )

        uniform = np.random.uniform(
            -1.0,
            1.0,
            size=(n_uniform, 3)
        )

        points = np.concatenate(
            [near_surface, uniform],
            axis=0
        )

        points = np.clip(points, -1.0, 1.0)

        all_points.append(points)

    all_points = np.stack(all_points, axis=0)

    flat_points = all_points.reshape(-1, 3)

    flat_sdf = flat_sdf = signed_distance_chunked(
        query,
        flat_points,
        chunk_size=16384
    )

    invalid = ~np.isfinite(flat_sdf)

    if invalid.any():
        print(f"Warning: {invalid.sum()} invalid SDF values")
        flat_sdf[invalid] = tau

    flat_sdf = np.clip(flat_sdf, -tau, tau) / tau

    all_sdf = flat_sdf.reshape(n_sets, n_points)

    return (
        all_points.astype(np.float32),
        all_sdf.astype(np.float32)
    )

def signed_distance_chunked(query, points, chunk_size=16384):
    """Return the signed distance of the points to the mesh, computed in chunks."""

    result = np.empty(
        len(points),
        dtype=np.float64
    )

    for start in range(0, len(points), chunk_size):
        end = min(start + chunk_size, len(points))

        result[start:end] = query.signed_distance(
            points[start:end]
        )

    return result

def sample_multiple_sdf_sets_from_loaded_mesh2(
    mesh,
    n_sets,
    n_points=8192,
    tau=0.1,
    grid_extent=1.1,
    query=None,
):
    """Sample several sets of query points (exact surface, fine and medium near-surface, uniform) with their truncated signed distances."""

    if query is None:
        query = trimesh.proximity.ProximityQuery(mesh)

    n_exact_surface = int(0.20 * n_points)
    n_near_fine = int(0.40 * n_points)
    n_near_medium = int(0.10 * n_points)

    n_uniform = (
        n_points
        - n_exact_surface
        - n_near_fine
        - n_near_medium
    )

    all_points = []
    all_sdf = []

    for _ in range(n_sets):
        #Exact surface samples; their SDF is exactly zero.
        exact_surface = mesh.sample(n_exact_surface)
        exact_sdf = np.zeros(
            n_exact_surface,
            dtype=np.float32,
        )

        #Fine near-surface samples.
        fine_base = mesh.sample(n_near_fine)
        near_fine = fine_base + np.random.normal(
            loc=0.0,
            scale=0.01,
            size=fine_base.shape,
        )

        #Medium-scale near-surface samples.
        medium_base = mesh.sample(n_near_medium)
        near_medium = medium_base + np.random.normal(
            loc=0.0,
            scale=0.03,
            size=medium_base.shape,
        )

        #Uniform samples from the same volume used during SDF inference.
        uniform = np.random.uniform(
            low=-grid_extent,
            high=grid_extent,
            size=(n_uniform, 3),
        )

        non_surface_points = np.concatenate(
            [near_fine, near_medium, uniform],
            axis=0,
        ).astype(np.float32)

        non_surface_sdf = signed_distance_chunked(
            query,
            non_surface_points,
            chunk_size=16384,
        )

        invalid = ~np.isfinite(non_surface_sdf)

        if invalid.any():
            raise RuntimeError(
                f"Found {invalid.sum()} invalid SDF values."
            )

        #Truncate and normalize SDF values to [-1, 1].
        non_surface_sdf = np.clip(
            non_surface_sdf,
            -tau,
            tau,
        ) / tau

        points = np.concatenate(
            [exact_surface, non_surface_points],
            axis=0,
        ).astype(np.float32)

        sdf = np.concatenate(
            [exact_sdf, non_surface_sdf],
            axis=0,
        ).astype(np.float32)

        assert points.shape == (n_points, 3)
        assert sdf.shape == (n_points,)

        all_points.append(points)
        all_sdf.append(sdf)

    return (
        np.stack(all_points, axis=0),
        np.stack(all_sdf, axis=0),
    )

def cylinder_radius_about_z(mesh):
    """Radius of the smallest cylinder about the z-axis that contains the mesh."""
    return float(
        np.linalg.norm(
            mesh.vertices[:, :2],
            axis=1,
        ).max()
    )

def rotate_and_normalize_height(mesh, rng):
    """Apply a random rotation and uniformly scale the mesh to span z = [-1, 1]."""

    #Work on a copy.
    mesh = mesh.copy()

    rotation = Rotation.random(
        random_state=rng,
    )

    transform = np.eye(4)
    transform[:3, :3] = rotation.as_matrix()

    mesh.apply_transform(transform)

    #Center along the z-axis.
    z_min = mesh.vertices[:, 2].min()
    z_max = mesh.vertices[:, 2].max()

    z_center = 0.5 * (z_min + z_max)

    mesh.apply_translation([
        0.0,
        0.0,
        -z_center,
    ])

    #Scale uniformly to a total height of 2.
    height = (
        mesh.vertices[:, 2].max()
        - mesh.vertices[:, 2].min()
    )

    if height <= 0:
        raise ValueError("Mesh has no valid z extent.")

    mesh.apply_scale(2.0 / height)

    trimesh.repair.fix_normals(
        mesh,
        multibody=True,
    )

    return mesh
