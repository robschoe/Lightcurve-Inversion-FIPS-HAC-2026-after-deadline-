"""Convert DAMIT shape models (obj.txt) into STL files in the challenge frame, one batch per call.

Each model is shifted so that its z-range is centred on 0 and scaled so that it runs from z = -1 to
z = 1. The radius of the smallest cylinder about the z-axis goes into the file name, as for the
other shapes of the dataset. Batch g holds the models (g - 1) * 1000 to g * 1000 - 1 of the archive.

Usage:
    python scripts/obj_parsing.py --damit-dir data/damit-20260705T000301Z --batch 1
"""

import argparse
import shutil
import tempfile
from pathlib import Path

import numpy as np
import trimesh

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "data" / "dataset"
FILES_PER_BATCH = 1000


def read_obj_vertices(path):
    """Return the vertices of an OBJ file as an array of shape (n, 3)."""

    vertices = []
    with open(path, "r") as f:
        for line in f:
            parts = line.split()
            if len(parts) == 4 and parts[0] == "v":
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return np.array(vertices)


def to_challenge_height(vertices):
    """Centre the z-range on 0 and scale all coordinates so that z runs from -1 to 1."""

    vertices = vertices.copy()
    z_min = vertices[:, 2].min()
    z_max = vertices[:, 2].max()
    vertices[:, 2] = vertices[:, 2] - z_min - (np.abs(z_max - z_min) / 2)

    z_min = vertices[:, 2].min()
    z_max = vertices[:, 2].max()
    return vertices * (2 / (z_max - z_min))


def replace_vertices_in_objtxt(input_path, output_path, vertices_new):
    """Write a copy of an OBJ file with new vertex coordinates and unchanged faces."""

    out_lines = []
    vertex_index = 0

    with open(input_path, "r") as f:
        for line in f:
            parts = line.split()

            if len(parts) == 4 and parts[0] == "v":
                x, y, z = vertices_new[vertex_index]
                out_lines.append(f"v {x:.6f} {y:.6f} {z:.6f}\n")
                vertex_index += 1
            else:
                out_lines.append(line)

    if vertex_index != len(vertices_new):
        raise ValueError(
            f"Number of replaced vertices ({vertex_index}) "
            f"does not match vertices_new ({len(vertices_new)})"
        )

    with open(output_path, "w") as f:
        f.writelines(out_lines)


def main():
    """Convert the models of one batch."""

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--damit-dir", type=Path, required=True, help="Unpacked DAMIT archive.")
    parser.add_argument("--batch", type=int, required=True, help="Batch number g (from 1).")
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--pattern", default="obj.txt", help="File name of the models.")
    parser.add_argument("--files-per-batch", type=int, default=FILES_PER_BATCH)
    args = parser.parse_args()

    #Sorted, so that the assignment of models to batches is the same on every system.
    files = sorted(args.damit_dir.rglob(args.pattern))
    files = files[args.files_per_batch * (args.batch - 1) : args.files_per_batch * args.batch]

    with tempfile.TemporaryDirectory() as tmp:
        for i, path in enumerate(files):
            vertices = to_challenge_height(read_obj_vertices(path))
            R = np.max(np.sqrt(vertices[:, 0] ** 2 + vertices[:, 1] ** 2))

            #Read back as OBJ by trimesh, so that the faces stay as in the archive.
            adjusted = Path(tmp) / f"{args.batch}_{i}.obj"
            replace_vertices_in_objtxt(path, adjusted, vertices)

            sample_dir = args.dataset_dir / f"batch{args.batch}" / f"sample{i}"
            if sample_dir.exists():
                shutil.rmtree(sample_dir)
            sample_dir.mkdir(parents=True)

            mesh = trimesh.load(adjusted, file_type="obj")
            mesh.export(sample_dir / f"asteroid{i}radius{R}.stl")
            print(f"{path}: R = {R}")


if __name__ == "__main__":
    main()
