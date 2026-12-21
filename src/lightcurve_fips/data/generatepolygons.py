import numpy as np
import trimesh
from numpy import random
from opensimplex import OpenSimplex

def add_noise_and_craters(mesh, noise_amp=0.02, noise_scale=2.0,
                          n_craters=30, crater_max_radius=0.25, crater_max_depth=0.2):
    """Add smooth noise and random craters to a mesh, followed by one Laplacian smoothing step."""

    verts = mesh.vertices.copy()
    normals = mesh.vertex_normals.copy()

    gen = OpenSimplex(random.randint(0,2**31-1))

    r = np.linalg.norm(verts, axis=1)
    dirs = verts / (r[:, None] + 1e-12)

    def noise_val(p, scale):
        """Return the OpenSimplex noise at p for the given scale."""
        return gen.noise3(p[0]*scale, p[1]*scale, p[2]*scale)

    noises = np.array([noise_val(d, noise_scale) for d in dirs], dtype=np.float32)
    verts += (normals * (noise_amp * noises)[:, None])

    crater_centers = []
    crater_radii = []
    crater_depths = []
    for i in range(n_craters):
        #Generate random angle.
        theta = random.random() * 2*np.pi
        #Generate random z coordinate.
        u = random.uniform(-1,1)
        #Random normalized direction to center of crater.
        dirc = np.array([np.cos(theta)*np.sqrt(1-u*u),
                         np.sin(theta)*np.sqrt(1-u*u), u],
                         dtype=np.float32)      
        #Save crater center.
        crater_centers.append(dirc)
        #Random crater radius.
        crater_radii.append(random.uniform(0.03, crater_max_radius))
        #Random crater depth.
        crater_depths.append(random.uniform(0.02, crater_max_depth))
    crater_centers = np.array(crater_centers)

    #Cos of angle between Vertex and crater center.
    dots = np.dot(dirs, crater_centers.T)
    #arccos is only defined on [-1, 1].
    dots = np.clip(dots, -1.0, 1.0)
    #Calculate angular distance.
    angles = np.arccos(dots)

    for j in range(len(crater_centers)):
        ang = angles[:, j]
        #Get vertices inside of crater.
        mask = ang < crater_radii[j]
        if not np.any(mask):
            continue
        #Closeness to center, 1 in center, 0 on edge.
        frac = 1.0 - (ang[mask] / crater_radii[j])
        #Smoothing of crater.
        falloff = 0.5 * (1 - np.cos(frac * np.pi))
        #Calculate relative depth of vertices.
        depth_vals = crater_depths[j] * falloff
        #Push vertices inside.
        verts[mask] -= (dirs[mask] * (depth_vals[:, None] * r[mask, None]))

    #Optional Laplacian smoothing against artifacts, here a single step:
    try:
        from scipy import sparse
        #Build adjacency from faces.
        faces = mesh.faces
        n = len(verts)
        I = np.hstack([faces[:,0], faces[:,1], faces[:,2]])
        J = np.hstack([faces[:,1], faces[:,2], faces[:,0]])
        data = np.ones(len(I))
        A = sparse.coo_matrix((data, (I, J)), shape=(n, n)).tocsr()
        #Symmetric
        A = A + A.T
        deg = np.array(A.sum(axis=1)).reshape(-1)
        L = sparse.eye(n) - A.multiply(1.0 / (deg+1e-12)[:,None])
        #One smoothing step.
        verts = verts - 0.1 * (L.dot(verts))
    except Exception:
        pass

    new_mesh = trimesh.Trimesh(vertices=verts, faces=mesh.faces, process=True)
    return new_mesh

def sample_points_in_cylinder(n_points, R):
    """Sample random points in the cylinder of radius R between z = -1 and 1, with points on both planes."""

    rng = np.random.default_rng()

    u = rng.random(n_points)
    #Random distance to (0,0,0).
    r = R * np.sqrt(u)
    #Random angle in cylinder.
    theta = rng.random(n_points) * 2 * np.pi

    x = r * np.cos(theta)
    y = r * np.sin(theta)
    #z between -1 and 1.
    z = rng.uniform(-1.0, 1.0, size=n_points)

    #Combine all generated coordinates.
    pts = np.column_stack([x, y, z])

    #Create points on z = 1 and z = -1.
    ru = np.sqrt(rng.random(2)) * R
    th = rng.random(2) * 2 * np.pi
    xx = ru * np.cos(th)
    yy = ru * np.sin(th)
    zz = np.array([1,-1])
    edges = np.column_stack([xx, yy, zz])

    pts = np.vstack([pts, edges])
    return pts

def points_to_convex_stl(points, out_path):
    """Save the convex hull of the points as STL and return it."""

    pcloud = trimesh.points.PointCloud(points)
    #Returns a trimesh.Trimesh.
    hull = pcloud.convex_hull
    hull.export(out_path)
    return hull
