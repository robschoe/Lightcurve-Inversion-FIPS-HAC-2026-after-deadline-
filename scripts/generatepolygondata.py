"""Generate batches of random convex polyhedra: convex hulls of random points in the bounding cylinder."""

from pathlib import Path
from numpy import random
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lightcurve_fips.data.generatepolygons import (sample_points_in_cylinder,points_to_convex_stl)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "data" / "dataset"
DATASET_DIR.mkdir(parents=True, exist_ok=True)

#Generate batches of random convex object meshes.
for h in range(1):
    root = DATASET_DIR/f"batch{43+h}"
    root.mkdir(exist_ok=True)
    for g in range (1000):
        root = DATASET_DIR/f"batch{43+h}/sample{g}"
        root.mkdir(exist_ok=True)

        #Sample a random radius in the interval [0.1, 5.0).
        R = random.rand()*4.9 +0.1
        #With increasing sample index, the point cloud gets more points.
        pts = sample_points_in_cylinder(2+(g//10), R)

        hull = points_to_convex_stl(pts, root / f"asteroid{g}radius{R}.stl")
        print("STL saved:", (root / f"asteroid{g}radius{R}.stl").absolute())
        print("Hull bounds z min/max:", hull.bounds[:,2])
