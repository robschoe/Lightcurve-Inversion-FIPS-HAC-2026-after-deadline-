"""Repair dataset meshes that are not watertight and save them as asteroid*_repaired.stl."""

from pathlib import Path

import trimesh
import pymeshfix
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lightcurve_fips.data.datamodification import load_as_mesh


def repair_mesh_with_pymeshfix(mesh):
    """Repair a mesh with PyMeshFix and fix its normals."""

    meshfix = pymeshfix.MeshFix(
        mesh.vertices,
        mesh.faces,
    )

    meshfix.repair(
        verbose=False,
        joincomp=True,
        remove_smallest_components=False,
    )

    repaired = trimesh.Trimesh(
        vertices=meshfix.v,
        faces=meshfix.f,
        process=True,
    )

    trimesh.repair.fix_normals(
        repaired,
        multibody=True,
    )

    return repaired

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "data" / "dataset"

OVERWRITE_ORIGINAL = False


def repair_mesh(mesh):
    """Apply simple trimesh repairs; not every mesh that is not watertight can be repaired this way."""

    mesh = mesh.copy()

    #Remove unused vertices.
    mesh.remove_unreferenced_vertices()

    #Remove duplicate and degenerate faces.
    mesh.update_faces(mesh.unique_faces())
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()

    #Fill simple holes.
    trimesh.repair.fill_holes(mesh)

    #Make normals and face winding consistent.
    trimesh.repair.fix_normals(
        mesh,
        multibody=True,
    )

    mesh.remove_unreferenced_vertices()

    return mesh


def main():
    """Repair every dataset mesh that is not watertight."""

    stl_files = sorted(
        DATASET_DIR.glob(
            "batch*/sample*/asteroid*.stl"
        )
    )

    #Skip the repaired files.
    stl_files = [
        path
        for path in stl_files
        if not path.stem.endswith("_repaired")
    ]

    print(f"STL files found: {len(stl_files)}")

    n_watertight_before = 0
    n_repaired_successfully = 0
    n_failed = 0

    for stl_path in stl_files:
        try:
            mesh = load_as_mesh(stl_path)

            before = mesh.is_watertight

            if before:
                n_watertight_before += 1
                continue

            print(f"\nNot watertight: {stl_path}")

            print(
                f"  Vertices: {len(mesh.vertices)}, "
                f"Faces: {len(mesh.faces)}"
            )

            repaired_mesh = repair_mesh(mesh)

            after = repaired_mesh.is_watertight

            if after:
                n_repaired_successfully += 1

                if OVERWRITE_ORIGINAL:
                    output_path = stl_path
                else:
                    output_path = stl_path.with_name(
                        f"{stl_path.stem}_repaired.stl"
                    )

                repaired_mesh.export(output_path)

                print(
                    f"  Repaired: {output_path}"
                )

            else:
                n_failed += 1

                print(
                    "  Not fully repairable with trimesh."
                )

        except Exception as exc:
            n_failed += 1

            print(
                f"\nError in {stl_path}: {exc}"
            )

    print("\n--- Summary ---")
    print(f"Total:                  {len(stl_files)}")
    print(f"Already watertight:     {n_watertight_before}")
    print(f"Repaired:               {n_repaired_successfully}")
    print(f"Not repaired/errors:    {n_failed}")


if __name__ == "__main__":
    main()
