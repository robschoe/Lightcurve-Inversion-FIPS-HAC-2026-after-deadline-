"""Split every set of 32768 SDF query points into four shuffled sets of 8192 points."""

import os

#Set these before importing NumPy if possible.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import zlib

import numpy as np
from tqdm.auto import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "data" / "dataset"

SOURCE_N_POINTS = 32768
TARGET_N_POINTS = 8192

#32768 / 8192 = 4.
SPLITS_PER_SOURCE = SOURCE_N_POINTS // TARGET_N_POINTS

#Names read by the dataset class and written by fix_sdf.py.
OUTPUT_POINTS_PREFIX = "points2"
OUTPUT_SDF_PREFIX = "sdf2"

OVERWRITE = False
GLOBAL_SEED = 42

#Start with 24 or 32. Increase only if disk throughput remains good.
N_WORKERS = 54

DELETE_SOURCE_FILES = True

def stable_folder_seed(folder, base_seed=42):
    """Return a reproducible seed from the folder path; Python's hash() differs between processes."""

    path_bytes = str(folder).encode("utf-8")

    return (
        zlib.crc32(path_bytes) + base_seed
    ) % (2**32)


def split_large_sdf_sets_for_sample(task):
    """Split all points_32768_*.npy / sdf_32768_*.npy pairs of a sample into shuffled sets of 8192 points."""

    folder, overwrite, global_seed, delete_source_files = task
    folder = Path(folder)

    try:
        point_files = sorted(
            folder.glob(f"points_{SOURCE_N_POINTS}_*.npy")
        )

        if not point_files:
            return {
                "status": "skipped",
                "folder": str(folder),
                "written": 0,
                "reason": "No source point files found",
            }

        rng = np.random.default_rng(
            stable_folder_seed(folder, global_seed)
        )

        n_written = 0

        for source_index, point_path in enumerate(point_files):
            suffix = point_path.stem.replace(
                f"points_{SOURCE_N_POINTS}_",
                "",
            )

            sdf_path = folder / (
                f"sdf_{SOURCE_N_POINTS}_{suffix}.npy"
            )

            if not sdf_path.exists():
                return {
                    "status": "error",
                    "folder": str(folder),
                    "written": n_written,
                    "reason": f"Missing matching SDF: {sdf_path.name}",
                }

            #mmap_mode="r" avoids copying the whole file immediately.
            points_source = np.load(
                point_path,
                mmap_mode="r",
            )

            sdf_source = np.load(
                sdf_path,
                mmap_mode="r",
            ).reshape(-1)

            if points_source.shape != (SOURCE_N_POINTS, 3):
                raise ValueError(
                    f"Unexpected point shape {points_source.shape} "
                    f"in {point_path.name}"
                )

            if sdf_source.shape != (SOURCE_N_POINTS,):
                raise ValueError(
                    f"Unexpected SDF shape {sdf_source.shape} "
                    f"in {sdf_path.name}"
                )

            #One shared permutation preserves point/SDF correspondence.
            permutation = rng.permutation(SOURCE_N_POINTS)

            for split_index in range(SPLITS_PER_SOURCE):
                start = split_index * TARGET_N_POINTS
                end = start + TARGET_N_POINTS

                output_index = (
                    source_index * SPLITS_PER_SOURCE
                    + split_index
                )

                output_points_path = folder / (
                    f"{OUTPUT_POINTS_PREFIX}_"
                    f"{TARGET_N_POINTS}_"
                    f"{output_index}.npy"
                )

                output_sdf_path = folder / (
                    f"{OUTPUT_SDF_PREFIX}_"
                    f"{TARGET_N_POINTS}_"
                    f"{output_index}.npy"
                )

                if (
                    not overwrite
                    and output_points_path.exists()
                    and output_sdf_path.exists()
                ):
                    continue

                indices = permutation[start:end]

                #Load only the selected subset into memory.
                points_part = np.ascontiguousarray(
                    points_source[indices],
                    dtype=np.float32,
                )

                sdf_part = np.ascontiguousarray(
                    sdf_source[indices],
                    dtype=np.float32,
                )

                #Write atomically: incomplete files are avoided if a worker
                #crashes while writing.
                points_tmp = output_points_path.with_suffix(
                    ".tmp.npy"
                )

                sdf_tmp = output_sdf_path.with_suffix(
                    ".tmp.npy"
                )

                np.save(points_tmp, points_part)
                np.save(sdf_tmp, sdf_part)

                points_tmp.replace(output_points_path)
                sdf_tmp.replace(output_sdf_path)

                n_written += 1

            if delete_source_files:
                expected_outputs_exist = all(
                    (
                        folder / (
                            f"{OUTPUT_POINTS_PREFIX}_"
                            f"{TARGET_N_POINTS}_"
                            f"{source_index * SPLITS_PER_SOURCE + split_index}.npy"
                        )
                    ).exists()
                    and
                    (
                        folder / (
                            f"{OUTPUT_SDF_PREFIX}_"
                            f"{TARGET_N_POINTS}_"
                            f"{source_index * SPLITS_PER_SOURCE + split_index}.npy"
                        )
                    ).exists()
                    for split_index in range(SPLITS_PER_SOURCE)
                )

                if not expected_outputs_exist:
                    raise RuntimeError(
                        "Not all split files exist; source files will be kept."
                    )

                del points_source
                del sdf_source

                point_path.unlink()
                sdf_path.unlink()

        return {
            "status": "success",
            "folder": str(folder),
            "written": n_written,
        }

    except Exception as exc:
        return {
            "status": "error",
            "folder": str(folder),
            "written": 0,
            "reason": repr(exc),
        }


def main():
    """Split the SDF sets of all samples in parallel."""

    sample_folders = sorted(
        folder
        for folder in DATASET_DIR.glob("batch*/sample*")
        if folder.is_dir()
        and any(
            folder.glob(
                f"points_{SOURCE_N_POINTS}_*.npy"
            )
        )
    )

    print(
        f"Found {len(sample_folders)} samples with "
        f"points_{SOURCE_N_POINTS}_*.npy"
    )

    tasks = [
        (
            folder,
            OVERWRITE,
            GLOBAL_SEED,
            DELETE_SOURCE_FILES,
        )
        for folder in sample_folders
    ]

    total_written = 0
    n_success = 0
    n_skipped = 0
    n_errors = 0

    with ProcessPoolExecutor(
        max_workers=N_WORKERS,
    ) as executor:

        results = executor.map(
            split_large_sdf_sets_for_sample,
            tasks,
            chunksize=1,
        )

        for result in tqdm(
            results,
            total=len(tasks),
            desc="Splitting point/SDF sets",
            unit="sample",
        ):
            total_written += result["written"]

            if result["status"] == "success":
                n_success += 1

            elif result["status"] == "skipped":
                n_skipped += 1

            else:
                n_errors += 1

                print(
                    f"\nError in {result['folder']}: "
                    f"{result.get('reason', 'unknown error')}"
                )

    print("\nFinished.")
    print(f"Successful samples: {n_success}")
    print(f"Skipped samples:    {n_skipped}")
    print(f"Failed samples:     {n_errors}")
    print(f"Written set pairs:  {total_written}")


if __name__ == "__main__":
    main()
