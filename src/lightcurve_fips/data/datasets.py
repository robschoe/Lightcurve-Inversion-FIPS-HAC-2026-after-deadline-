import numpy as np
from pathlib import Path
import torch
from torch.utils.data import Dataset
import re
import os
from lightcurve_fips.data.lightcurves import load_lightcurve
from lightcurve_fips.training.utils import parse_radius_from_stl

R_max = 6

TOP_BOTTOM_SWAP = [3 * d + k for d in range(7) for k in (0, 2, 1)]

def get_batch_number(sample_folder):
    """Return the batch number of a sample folder."""

    match = re.search(
        r"batch(\d+)",
        sample_folder.parent.name
    )

    if match is None:
        raise ValueError(
            f"No batch number found: {sample_folder}"
        )

    return int(match.group(1))

class AsteroidSDFPointDatasetCombined(Dataset):
    """Dataset of the binary and intensity lightcurves of each shape with one set of SDF query points."""

    def __init__(self, root, n_points=8192, max_samples=None, random_sampling=True, augment=False, lc_cache=None, samples_per_batch=None, lc_cache_alt=None, alt_prob=0.0):
        """Collect the valid samples below root and open the optional lightcurve caches."""

        PROJECT_ROOT = Path(__file__).resolve().parents[3]
        self.augment = augment
        self.root = PROJECT_ROOT / root
        self.random_sampling = random_sampling
        self.n_points = n_points
        self.samples = []

        #samples_per_batch: keep only the first N valid samples of every batch folder (None = all).
        if samples_per_batch is None:
            candidates = sorted(self.root.rglob("sample*"))
        else:
            candidates = [s for b in sorted(self.root.glob("batch*")) for s in sorted(b.glob("sample*"))]
        per_batch = {}

        for sample_folder in candidates:
            if get_batch_number(sample_folder) == 82:
                continue
            if samples_per_batch is not None and per_batch.get(sample_folder.parent, 0) >= samples_per_batch:
                continue
            has_stl = any(sample_folder.glob("asteroid*.stl"))

            if not has_stl:
                continue

            if not sample_folder.is_dir():
                continue

            lc_bin_files = sorted(sample_folder.glob("lc_bin*.csv"))
            lc_intens_files = sorted(sample_folder.glob("lc_intens*.csv"))

            if not lc_bin_files or not lc_intens_files:
                continue

            point_files = list(
                sample_folder.glob(
                    f"points2_{self.n_points}_*.npy"
                )
            )

            sdf_files = list(
                sample_folder.glob(
                    f"sdf2_{self.n_points}_*.npy"
                )
            )

            if not point_files or not sdf_files:
                continue

            stl_path = sorted(sample_folder.glob("asteroid*.stl"))[0]

            valid = True

            if valid:
                self.samples.append({
                    "folder": sample_folder,
                    "radius_real": parse_radius_from_stl(stl_path),
                    "lc_bin": lc_bin_files[0].name,
                    "lc_intens": lc_intens_files[0].name,
                    "point_files": tuple(sorted(p.name for p in point_files if "tmp" not in p.stem)),
                    "sdf_files": tuple(sorted(p.name for p in sdf_files if "tmp" not in p.stem)),
                })
                per_batch[sample_folder.parent] = per_batch.get(sample_folder.parent, 0) + 1

            if (
                max_samples is not None
                and len(self.samples) >= max_samples
            ):
                break

        print(f"Found {len(self.samples)} valid samples")
        #Optional: all lightcurves precomputed by scripts/build_lc_cache.py (identical values).
        self.lc_cache = None
        if lc_cache is not None:
            cache_path = PROJECT_ROOT / lc_cache
            row_of = {name: row for row, name in enumerate(cache_path.with_suffix(".txt").read_text().splitlines())}
            try:
                self.cache_rows = [row_of[str(s["folder"].relative_to(self.root))] for s in self.samples]
            except KeyError as missing:
                raise RuntimeError(f"{missing} is not in {cache_path}, run scripts/build_lc_cache.py again.")
            self.lc_cache = np.load(cache_path, mmap_mode="r")
            #Optional second cache: the same samples under another camera model (camera augmentation, training only).
            self.lc_cache_alt, self.alt_prob = None, alt_prob
            if lc_cache_alt is not None:
                alt_path = PROJECT_ROOT / lc_cache_alt
                alt_of = {name: row for row, name in enumerate(alt_path.with_suffix(".txt").read_text().splitlines())}
                self.alt_rows = [alt_of.get(str(s["folder"].relative_to(self.root)), -1) for s in self.samples]
                self.lc_cache_alt = np.load(alt_path, mmap_mode="r")
                print(f"Camera augmentation: {sum(r >= 0 for r in self.alt_rows)} of {len(self.samples)} samples have alternative curves")

    def __len__(self):
        """Return the number of samples."""
        return len(self.samples)

    def __getitem__(self, idx):
        """Return the lightcurves, one set of query points with their SDF values and the normalized radius of a sample."""

        sample = self.samples[idx]

        folder = sample["folder"]
        radius_real = sample["radius_real"]

        if self.lc_cache is not None:
            lc = np.array(self.lc_cache[self.cache_rows[idx]])
            #Camera augmentation: orthographic (half of the cases) or mixed = centre orthographic, top/bottom perspective.
            if self.lc_cache_alt is not None and self.alt_rows[idx] >= 0 and np.random.rand() < self.alt_prob:
                alt = np.array(self.lc_cache_alt[self.alt_rows[idx]])
                if np.random.rand() < 0.5:
                    lc = alt
                else:
                    lc[:, :, 0::3] = alt[:, :, 0::3]
        else:
            lc_bin = load_lightcurve(folder / sample["lc_bin"])
            lc_intens = load_lightcurve(folder / sample["lc_intens"])
            lc = np.stack([lc_bin, lc_intens], axis=0)

        point_files = [folder / name for name in sample["point_files"]]
        sdf_files = [folder / name for name in sample["sdf_files"]]

        if self.random_sampling:
            k = np.random.randint(len(point_files))
        else:
            k=0


        if not point_files:
            raise FileNotFoundError(
                f"No point files found in {folder}. "
                f"Pattern: points2_{self.n_points}_*.npy"
            )

        if not sdf_files:
            raise FileNotFoundError(
                f"No SDF files found in {folder}. "
                f"Pattern: sdf2_{self.n_points}_*.npy"
            )

        if len(point_files) != len(sdf_files):
            raise ValueError(
                f"Different numbers of point and SDF files "
                f"in {folder}: {len(point_files)} vs. {len(sdf_files)}"
            )

        points = np.load(point_files[k]).astype(np.float32)
        sdf = np.load(sdf_files[k]).astype(np.float32)

        radius_input = radius_real / R_max

        lc = np.transpose(lc, (0, 2, 1))

        if self.augment:
            #Cyclic shift by s frames = rotation of the object by -2*pi*s/F about z.
            frames = lc.shape[-1]
            s = np.random.randint(frames)
            lc = np.roll(lc, -s, axis=-1)
            angle = -2.0 * np.pi * s / frames
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            x, y = points[:, 0].copy(), points[:, 1].copy()
            points[:, 0] = cos_a * x - sin_a * y
            points[:, 1] = sin_a * x + cos_a * y
            #Mirror at z = 0 = swap top and bottom camera of every direction.
            if np.random.rand() < 0.5:
                points[:, 2] = -points[:, 2]
                lc = lc[:, TOP_BOTTOM_SWAP, :]
            lc = np.ascontiguousarray(lc)

        lc = torch.from_numpy(lc)
        points = torch.from_numpy(points)
        sdf = torch.from_numpy(sdf)
        radius = torch.tensor(radius_input, dtype=torch.float32)

        return lc, points, sdf, radius

def fourier_parity(n):
    """Return +1 for the constant and cosine terms and -1 for the sine terms, in the order of axis_basis."""

    K = (n - 1) // 2
    return np.concatenate([np.ones(K + 1), -np.ones(K)]).astype(np.float32)


class AsteroidFourierDataset(AsteroidSDFPointDatasetCombined):
    """Dataset with the samples and lightcurves of AsteroidSDFPointDatasetCombined and the Fourier coefficients as target."""

    def __init__(self, root, coeff_name="fourier_K12_G64.npy", **kwargs):
        """Collect the samples and check that all of them have Fourier coefficients."""

        super().__init__(root, **kwargs)
        self.coeff_name = coeff_name
        missing = [s["folder"] for s in self.samples if not (s["folder"] / coeff_name).is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} samples without {coeff_name}, e.g. {missing[0]}. "
                                    "Run scripts/generate_fourier_coeffs.py first.")

    def __getitem__(self, idx):
        """Return the lightcurves, the Fourier coefficients and the normalized radius of a sample."""

        sample = self.samples[idx]
        folder = sample["folder"]

        if self.lc_cache is not None:
            lc = np.array(self.lc_cache[self.cache_rows[idx]])
            if self.lc_cache_alt is not None and self.alt_rows[idx] >= 0 and np.random.rand() < self.alt_prob:
                alt = np.array(self.lc_cache_alt[self.alt_rows[idx]])
                if np.random.rand() < 0.5:
                    lc = alt
                else:
                    lc[:, :, 0::3] = alt[:, :, 0::3]
        else:
            lc = np.stack([load_lightcurve(folder / sample["lc_bin"]),
                           load_lightcurve(folder / sample["lc_intens"])], axis=0)

        coeffs = np.load(folder / self.coeff_name).astype(np.float32)
        lc = np.transpose(lc, (0, 2, 1))

        if self.augment:
            #Only quarter turns: shifting by F/4 frames rotates the object by -90 degrees about z,
            #which maps the coefficients exactly onto each other.
            frames = lc.shape[-1]
            quarter = np.random.randint(4)
            lc = np.roll(lc, -quarter * frames // 4, axis=-1)
            parity = fourier_parity(coeffs.shape[0])
            for _ in range(quarter):
                coeffs = np.transpose(coeffs, (1, 0, 2)) * parity[None, :, None]
            #Mirror at z = 0 = swap top and bottom camera; the sine terms in z change sign.
            if np.random.rand() < 0.5:
                coeffs = coeffs * parity[None, None, :]
                lc = lc[:, TOP_BOTTOM_SWAP, :]
            lc = np.ascontiguousarray(lc)
            coeffs = np.ascontiguousarray(coeffs)

        radius = torch.tensor(sample["radius_real"] / R_max, dtype=torch.float32)
        return torch.from_numpy(lc), torch.from_numpy(coeffs), radius

class AsteroidSDFPointDatasetBinary(Dataset):
    """Dataset of the binary lightcurves of each shape with one set of SDF query points."""

    def __init__(self, root, n_points=8192, max_samples=None):
        """Collect the samples below root that have binary lightcurves and SDF files."""

        PROJECT_ROOT = Path(__file__).resolve().parents[3]
        DATASET_ROOT = PROJECT_ROOT / root
        self.root = DATASET_ROOT
        self.n_points = n_points
        self.samples = []

        for p in self.root.rglob("sample*"):
            if not p.is_dir():
                continue

            has_brightness = any(p.glob("lc_bin*.csv"))
            has_points = any(p.glob(f"points2_{n_points}_*.npy"))
            has_sdf = any(p.glob(f"sdf2_{n_points}_*.npy"))

            if has_brightness and has_points and has_sdf:
                self.samples.append(p)

                if max_samples is not None and len(self.samples) >= max_samples:
                    break

        print(f"Found {len(self.samples)} samples")

    def __len__(self):
        """Return the number of samples."""
        return len(self.samples)

    def __getitem__(self, idx):
        """Return the binary lightcurves, one set of query points with their SDF values and the normalized radius of a sample."""

        folder = self.samples[idx]

        csv_path = sorted(folder.glob("lc_bin*.csv"))[0]

        lc = load_lightcurve(csv_path)

        point_files = sorted(folder.glob(f"points2_{self.n_points}_*.npy"))
        sdf_files = sorted(folder.glob(f"sdf2_{self.n_points}_*.npy"))

        k = np.random.randint(len(point_files))

        points = np.load(point_files[k]).astype(np.float32)
        sdf = np.load(sdf_files[k]).astype(np.float32)

        stl_path = sorted(folder.glob("asteroid*.stl"))[0]

        radius_real = parse_radius_from_stl(stl_path)

        radius_input = radius_real / R_max

        lc = torch.tensor(lc.T, dtype=torch.float32)
        points = torch.tensor(points, dtype=torch.float32)
        sdf = torch.tensor(sdf, dtype=torch.float32)
        radius = torch.tensor(radius_input, dtype=torch.float32)

        return lc, points, sdf, radius

class AsteroidDataset(Dataset):
    """Dataset of the lightcurves of each shape with its voxel grid."""

    def __init__(self, root, resolution=32):
        """Collect the samples below root that have lightcurves and a voxel grid."""

        PROJECT_ROOT = Path(__file__).resolve().parents[3]
        DATASET_ROOT = PROJECT_ROOT / root
        self.root = DATASET_ROOT
        self.resolution = resolution

        self.samples = sorted([
            p for p in self.root.rglob("sample*")
            if list(p.glob("brightness*.csv"))
            and list(p.glob("voxels.npy"))
        ])

        print(f"Found {len(self.samples)} samples in {self.root}")
        
        if len(self.samples) == 0:
            raise ValueError(
                f"No samples found in {self.root}. "
                "Expected folders like sample_00000/lightcurve.csv and shape.stl"
            )

    def __len__(self):
        """Return the number of samples."""
        return len(self.samples)

    def __getitem__(self, idx):
        """Return the lightcurves, the voxel grid and the radius of a sample."""

        folder = self.samples[idx]

        lc = load_lightcurve(list(folder.glob("brightness*.csv"))[0])
        vox = np.load(folder / "voxels.npy")
        radius=re.search("radius(.*).stl",os.path.basename(list(folder.glob("brightness*.csv"))[0]))

        #Lightcurve: (frames, cameras) -> (cameras, frames).
        lc = torch.tensor(lc.T, dtype=torch.float32)

        #Voxels: (D, H, W).
        vox = torch.tensor(vox, dtype=torch.float32)

        radius = torch.tensor(float(radius.group(1)), dtype=torch.float32)

        return lc, vox, radius

def valid_npy_file(path, expected_shape):
    """Check that an .npy file can be read and has the expected shape."""
    try:
        path = Path(path)

        if not path.is_file():
            return False

        if path.stat().st_size == 0:
            return False

        array = np.load(
            path,
            mmap_mode="r"
        )

        return array.shape == expected_shape

    except (EOFError, ValueError, OSError):
        return False
