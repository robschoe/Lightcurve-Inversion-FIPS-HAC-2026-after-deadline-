import trimesh
import numpy as np

def normalize_mesh_height_and_get_radius(stl_in, stl_out=None):
    """Scale a mesh uniformly to z from -1 to 1, save it if stl_out is given and return it with its radius."""

    mesh = trimesh.load(stl_in)
    if isinstance(mesh, trimesh.Scene):
        #Merge all geometries of a scene into one mesh.
        mesh = trimesh.util.concatenate(list(mesh.geometry.values()))

    #Work on a copy.
    mesh = mesh.copy()

    #Shape (N, 3).
    verts = mesh.vertices

    z_min = verts[:,2].min()
    z_max = verts[:,2].max()
    if z_max == z_min:
        raise ValueError("Mesh has zero z-extent; cannot normalize height.")

    #new_z = (z - z_mid) * scale lies in [-1, 1] for scale = 2 / (z_max - z_min).
    scale = 2.0 / (z_max - z_min)

    #Center z_mid at 0.
    z_mid = 0.5 * (z_min + z_max)

    #Shift and scale all vertices uniformly.
    verts_scaled = (verts - np.array([0.0, 0.0, z_mid])) * scale

    #Clip z to [-1, 1] against rounding errors.
    verts_scaled[:,2] = np.clip(verts_scaled[:,2], -1.0, 1.0)
    #Build the scaled mesh.
    mesh_scaled = trimesh.Trimesh(vertices=verts_scaled, faces=mesh.faces, process=True)

    #Radius R = max sqrt(x^2 + y^2).
    radii = np.sqrt(verts_scaled[:,0]**2 + verts_scaled[:,1]**2)
    R = float(radii.max())

    #Save the mesh if a path is given.
    if stl_out is not None:
        mesh_scaled.export(stl_out)

    return mesh_scaled, R

def load_as_mesh(path):
    """Load an STL file robustly as trimesh.Trimesh."""

    loaded = trimesh.load(path, force="mesh")

    if isinstance(loaded, trimesh.Scene):
        meshes = [
            geometry
            for geometry in loaded.geometry.values()
            if isinstance(geometry, trimesh.Trimesh)
        ]

        if not meshes:
            raise ValueError("Scene contains no Trimesh.")

        return trimesh.util.concatenate(meshes)

    if not isinstance(loaded, trimesh.Trimesh):
        raise ValueError(
            f"Unexpected type: {type(loaded)}"
        )

    return loaded
