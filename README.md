# Lightcurve-Based Asteroid Shape Reconstruction

This project reconstructs the 3D shape of asteroid-like objects from multi-camera lightcurves with a
neural network that predicts a truncated signed distance function (SDF).

A convolutional encoder turns the binary and intensity lightcurves of an object into a latent code.
An MLP decoder predicts the truncated signed distance at arbitrary 3D query points from this code,
and the zero level set is extracted as an STL mesh with Marching Cubes.

The project was developed for the **Helsinki Asteroid Challenge 2026** (HAC 2026) of the Finnish
Inverse Problems Society and is part of the master's thesis *Deep Learning-based 3D Reconstruction
of Asteroid Models from Lightcurve Data* (TU Dortmund, 2026). The challenge provided lightcurves of
ten objects, simulated in Blender and recorded in a laboratory setup. Three objects were published
together with their shapes; the other seven had to be reconstructed from their lightcurves.

## Objective

The project investigates whether lightcurves from several illumination and viewing directions
contain enough information to reconstruct the approximate 3D shape of an object, and whether a
network trained only on synthetic shapes and lightcurves can do so for the challenge objects.

The reconstruction pipeline is:

$$
\text{STL mesh}
\rightarrow
\text{lightcurve simulation}
\rightarrow
\text{neural encoder}
\rightarrow
\text{latent code}
\rightarrow
\text{SDF decoder}
\rightarrow
\text{STL reconstruction}
$$

## Method Overview

### Input data

Each training sample consists of:

- an STL mesh in the challenge frame,
- its binary and intensity lightcurves,
- sampled 3D query points with their truncated signed distances,
- the radius $R$ of the object about its rotation axis.

The lightcurves cover one rotation in 360 frames. They are recorded at seven illumination angles,
each with a horizontal, an upper and a lower camera, so by 21 cameras, and each curve is divided by
its mean. The lightcurve tensor has the shape

$$
(B, M, C, F)
$$

where $B$ is the batch size, $M = 2$ the number of modalities (binary and intensity), $C = 21$ the
number of cameras and $F = 360$ the number of frames.

### Shape representation

The shape is described by its signed distance function $d(\mathbf{x})$, the distance of a point
$\mathbf{x}$ to the surface with a sign. As in trimesh, the sign is **positive inside**:

$$
d(\mathbf{x}) > 0 \quad \text{inside}, \qquad
d(\mathbf{x}) = 0 \quad \text{on the surface}, \qquad
d(\mathbf{x}) < 0 \quad \text{outside}.
$$

For training, the distances are truncated at $\tau = 0.1$ and divided by $\tau$, so that they lie
in $[-1, 1]$ (see Coordinate Convention).

### Neural network

`LightcurveSDFNet` consists of two parts:

1. `LightcurveEncoderResidual`  
   A 1D convolutional encoder with circular padding, dilated residual blocks, pooling and a linear
   projection. It treats the lightcurves as periodic signals and returns a latent code of 256
   values.

2. `SDFDecoder2`  
   An MLP with layers of 512, 512, 512 and 256 units and SiLU activations. Its input, made of the
   latent code, the positional encoding of the query point and the normalised radius, is appended
   again after the second layer (skip connection).

The positional encoding with $N_f = 8$ frequencies is

$$
\gamma(\mathbf{p}) =
\left[
\mathbf{p},
\sin(2^0\pi\mathbf{p}),
\cos(2^0\pi\mathbf{p}),
\dots,
\sin(2^{N_f-1}\pi\mathbf{p}),
\cos(2^{N_f-1}\pi\mathbf{p})
\right].
$$

With `DECODER=fourier`, the `FourierDecoder` predicts the coefficients of a truncated 3D Fourier
series of the SDF instead, a variant examined in the thesis.

### Synthetic data

The training set holds 136,414 shapes of seven families: DAMIT asteroid models, random convex
polyhedra, cubes, spheres, ellipsoids, bone-like shapes and rotated copies of the three public
challenge objects. Part of the shapes also carries added craters and mountains. Two renderers
produce the lightcurves:

- the **first renderer** (`lightcurvegeneration.py`), an orthographic z-buffer renderer, which
  produced the curves of the earlier training runs;
- the **second renderer** (`render_blender_like.py`), which reproduces the official Blender curves
  (perspective camera, shadow map, sRGB tone curve, binary curves from the Otsu threshold of the
  first frame) and offers orthographic and mixed cameras as options. The final model was trained on
  its curves.

## Repository Structure

```text
project-root/
├── scripts/
│   ├── generatepolygondata.py         # random convex polyhedra
│   ├── generate_cube.py               # rotated cubes
│   ├── generate_orbs.py               # spheres and ellipsoids
│   ├── generate_bones.py              # bone-like shapes
│   ├── generate_rotated_originals.py  # rotated copies of the public objects
│   ├── obj_parsing.py                 # DAMIT models (obj.txt) -> STL in the challenge frame
│   ├── add_craters_to_data.py         # craters and mountains on existing batches
│   ├── fix_stl.py                     # repair of meshes that are not watertight
│   ├── generate_sdfsamples.py         # query points with truncated signed distances
│   ├── split_sdf.py                   # split into sets of 8192 points
│   ├── fix_sdf.py                     # check of the samples by reconstruction
│   ├── lightcurvegeneration.py        # first renderer
│   ├── render_blender_like.py         # second renderer
│   ├── build_lc_cache.py              # all lightcurves in one array for training
│   ├── generate_fourier_coeffs.py     # targets of the Fourier decoder
│   ├── trainnet_sdf.py                # training, settings via environment variables
│   ├── reconstruct_hac.py             # reconstruction of challenge objects
│   ├── evaluate_all_checkpoints.py    # evaluation of all checkpoints
│   ├── evaluate_meshes.py             # evaluation of given meshes and reference shapes
│   ├── collect_results.py             # result tables
│   ├── curve_residuals.py             # official against rendered curves per camera model
│   └── input_curve_experiment.py      # reconstructions from different input curves
│
├── src/
│   └── lightcurve_fips/
│       ├── data/
│       │   ├── datasets.py
│       │   ├── datamodification.py
│       │   ├── generatedata.py
│       │   ├── generatepolygons.py
│       │   └── lightcurves.py
│       ├── evaluation/
│       │   └── evaluate.py
│       ├── models/
│       │   ├── lightcurve_encoder.py
│       │   └── sdf_decoder.py
│       ├── rendering/
│       │   └── camera_setup.py
│       └── training/
│           └── utils.py
│
├── docs/
│   └── figures/
│       └── example_reconstruction.png
├── thesis_figures.py                  # figures of the thesis
├── TRAINING_RUNS.md                   # settings of all training runs
├── data/                              # not included, see Data
├── checkpoints/
│   └── sdf/                           # written by trainnet_sdf.py
└── README.md
```

## Installation

Python 3.10 or newer and a CUDA-capable GPU for training and rendering are recommended.
Install PyTorch with CUDA support as described on pytorch.org, then the other packages:

```bash
pip install numpy scipy pandas trimesh rtree networkx scikit-image pymeshfix meshio opensimplex tqdm wandb
```

Only single scripts need `open3d` (`generate_fourier_coeffs.py`), `fast-simplification` (mesh
decimation in `generate_rotated_originals.py`) and `matplotlib` and `fonttools`
(`thesis_figures.py`). The scripts add `src/` to the Python path themselves; run them from the
repository root. Training logs to Weights & Biases; with `WANDB_MODE=offline`, the logs stay local.

## Data

The data are not part of the repository. The scripts expect:

- `data/dataset/batch<g>/sample<i>/`: the synthetic dataset (see Data Format), created by the
  scripts below;
- the unpacked DAMIT archive for `obj_parsing.py`;
- `data/HAC_data_May_8/`: the official challenge data;
- `data/hac_truth/`: the true shapes of the challenge objects, published after the challenge.

The evaluation of the thesis also uses the list of the 200 fixed validation shapes (`samples.txt`,
option `--sample-list` of the evaluation scripts) and a families file for `collect_results.py`.

## Typical Workflow

Batch numbers, sample counts and similar settings are constants at the top of the scripts or
command-line options (`--help`).

1. Create the shapes:

   ```bash
   python scripts/generatepolygondata.py
   python scripts/generate_cube.py
   python scripts/generate_orbs.py
   python scripts/generate_bones.py
   python scripts/generate_rotated_originals.py
   python scripts/obj_parsing.py --damit-dir data/damit-20260705T000301Z --batch 1
   python scripts/add_craters_to_data.py
   ```

2. Repair the meshes and sample the truncated signed distances. With `DELETE_FAILED = True`,
   `fix_sdf.py` removes shapes whose samples never pass its check.

   ```bash
   python scripts/fix_stl.py
   python scripts/generate_sdfsamples.py
   python scripts/split_sdf.py
   python scripts/fix_sdf.py
   ```

3. Render the lightcurves with the second renderer and store all curves in one array
   (`data/lc_cache.npy`). The old curves are kept in `data/lc_backup_before_blender`; the first
   renderer is `lightcurvegeneration.py`.

   ```bash
   python scripts/render_blender_like.py --batches 1-200 --in-place
   python scripts/build_lc_cache.py
   ```

4. Train the final model. `TRAINING_RUNS.md` lists the settings of every run of the thesis.

   ```bash
   RUN_NAME=G_blender DECODER=mlp EPOCHS=600 LR=5e-5 INIT= LC_CACHE_ALT= python scripts/trainnet_sdf.py
   ```

5. Reconstruct a challenge object from its official curves, or any object from its curve files:

   ```bash
   python scripts/reconstruct_hac.py --checkpoint checkpoints/sdf/best_by_voxel_score_G_blender.pth \
       --object 4 --impute 0 --out results/G/obj4.stl
   python scripts/reconstruct_hac.py --checkpoint checkpoints/sdf/best_by_voxel_score_G_blender.pth \
       --binary BINARY.txt --intensity INTENSITY.txt --radius R --impute 0 --out MESH.stl
   ```

6. Evaluate the checkpoints and the reference shapes, and collect the tables:

   ```bash
   python scripts/evaluate_all_checkpoints.py --root checkpoints --hac-raw-dir data/HAC_data_May_8 --truth-dir data/hac_truth
   python scripts/evaluate_meshes.py --method ellipsoid --sets hac410 val --hac-objects 1-10
   python scripts/collect_results.py --families families.txt
   ```

`python thesis_figures.py --help` lists the figures of the thesis and the inputs each one needs.

## Data Format

Each sample is stored in its own folder:

```text
batch<g>/sample<i>/
├── asteroid<i>radius<R>.stl            # shape in the challenge frame, R in the file name
├── asteroid<i>radius<R>_repaired.stl   # optional, from fix_stl.py
├── lc_bin_<name>.csv                   # binary lightcurves
├── lc_intens_<name>.csv                # intensity lightcurves
├── points2_8192_<k>.npy                # query points in normalised coordinates
├── sdf2_8192_<k>.npy                   # truncated signed distances at these points
└── fourier_K12_G64.npy                 # optional, from generate_fourier_coeffs.py
```

The CSV files have the format of the official files: one row per frame, and 28 curves in groups of
four per illumination angle (two horizontal views, the upper and the lower camera), of which the
network uses 21. `generate_sdfsamples.py` samples four sets of 32768 points per shape, and
`split_sdf.py` splits each of them into four sets of 8192 points. Training draws one stored set at
random.

## Coordinate Convention

In the challenge frame, the rotation axis is the $z$-axis, every object runs from $z = -1$ to
$z = 1$, and $R$ is the radius of the smallest cylinder about the $z$-axis that contains the object.

Before SDF sampling and training, the horizontal coordinates are divided by $R$:

$$
x_{\mathrm{norm}} = \frac{x}{R},
\qquad
y_{\mathrm{norm}} = \frac{y}{R},
$$

so that every shape fits into the cube $[-1, 1]^3$. The network receives the radius divided by the
constant $R_{\max} = 6$, slightly above the largest training radius of 5.80:

$$
r_{\mathrm{model}} = \frac{R}{R_{\max}}.
$$

The signed distances are truncated at $\tau = 0.1$ and normalised to $[-1, 1]$:

$$
\mathrm{TSDF}(\mathbf{x}) =
\frac{\mathrm{clip}\left(\mathrm{SDF}(\mathbf{x}), -\tau, \tau\right)}{\tau}.
$$

## Training

The network is trained to predict the truncated signed distances at the query points.

- Loss: smooth L1 with $\beta = 0.1$. Points near the surface ($|t| < 0.2$) are weighted six times
  as strongly as the others (`SURFACE_WEIGHT=5`).
- Optimiser: AdamW (weight decay $10^{-5}$), batch size 256, cosine learning-rate schedule
  (peak $5\cdot10^{-5}$ for the final model), gradient clipping at norm 1.0, bfloat16 mixed
  precision.
- Augmentation: a cyclic shift of the curves by a random number of frames together with the
  corresponding rotation of the query points about the $z$-axis, and with probability 1/2 an
  exchange of the upper and lower cameras together with a reflection at $z = 0$.
- Split: 90 % training and 10 % validation shapes, with a fixed seed (42).
- Every 10 epochs, 20 validation shapes are reconstructed; the checkpoint with the best unit-box
  Dice is kept as `checkpoints/sdf/best_by_voxel_score_<RUN_NAME>.pth`.

## Reconstruction

1. Evaluate the network on a regular grid in $[-1.1, 1.1]^3$ (512³ points by default in
   `reconstruct_hac.py`, 256³ in the batch evaluation).
2. Extract the zero level set with Marching Cubes and undo the normalisation ($x$ and $y$ times $R$).
3. Keep the largest connected component and repair the mesh.
4. Convention step: scale $x$ and $y$ so that the largest distance from the axis is exactly $R$,
   and $z$ so that the object runs from $-1$ to $1$, as the challenge requires.

`reconstruct_hac.py` can additionally replace the official binary curves by those of the rendered
reconstruction and run the network again (`--impute`), and average over phase-shifted curves
(`--tta`). The replacement is not part of the final procedure (see Known Issues), so use
`--impute 0`.

## Example Reconstruction

The following example shows a ground-truth asteroid mesh and the corresponding
mesh reconstructed from its simulated multi-camera lightcurves.

![Ground-truth and reconstructed asteroid mesh](docs/figures/example_reconstruction.png)

The reconstruction captures the overall geometry and orientation of the object.
Fine surface details may differ due to the limited lightcurve information,
SDF resolution, and mesh extraction process.

## Evaluation

`evaluate_all_checkpoints.py` and `evaluate_meshes.py` compare reconstructions with the true shapes,
each with and without the convention step:

- **Dice** (`shared_box_dice`): voxel overlap on a grid of edge length 0.02 in the challenge frame,
  without alignment, as in the official evaluation of the challenge, whose voxel measure is
  $S_{vox1} = 1 - \mathrm{Dice}$;
- **IoU** (`shared_box_iou`), with the second voxel measure $S_{vox2} = 1 - \mathrm{IoU}$;
- the **official side-view measure** (`official_projection`), which compares the outlines of the
  projected meshes; 1 means identical outlines;
- the **unit-box Dice** (`voxel_score`), with both meshes scaled into a unit box, as in the
  validation during training.

The scripts also report a side-view similarity along 13 axes, a normalised boundary distance and
the extent of each reconstruction. Higher values mean a closer match, except for $S_{vox1}$,
$S_{vox2}$ and the boundary distance. The ellipsoid with the semi-axes $(R, R, 1)$ and the convex
hull of the true shape serve as references.

## Results

Mean Dice with the convention step on the secret objects 4–9, which were evaluated in the challenge
and whose true shapes were published afterwards:

| Reconstruction | Mean Dice, objects 4–9 |
|---|---|
| Ellipsoid of the given size | 0.619 |
| Submitted reconstructions | 0.643 |
| Final model G (second renderer) | 0.677 |
| Convex hull of the true shape (reference) | 0.810 |

The published reconstructions of the winning team (Rice) reach 0.742 under the same evaluation. On
200 synthetic validation shapes, G reaches a mean Dice of 0.907.

## Reproducibility

Fixed seeds are used for the dataset split (42), for the cubes, spheres, ellipsoids and rotated
copies, for splitting the SDF samples and for the surface points of the second renderer.
`INIT_SEED` fixes the initialisation of a training run. The random polyhedra, bone-like shapes,
craters and SDF samples are not seeded, so a regenerated dataset differs from the one used in the
thesis. Exact results may also vary with:

- GPU hardware,
- CUDA and PyTorch versions,
- parallel data loading,
- mesh repair algorithms,
- floating-point operations.

## Known Issues

- For objects with large flat faces, the Otsu threshold of the first compressed video frame depends
  on the compression noise, so that their official binary curves cannot be reproduced by rendering
  (object 2, the cube). `reconstruct_hac.py` can replace them by rendered binary curves (`--impute`,
  default 1), but choosing between the reconstructions by the deviation of the intensity curves is
  not reliable. The replacement is therefore not part of the final procedure; use `--impute 0`.
- The official simulated curves were not all produced with the same camera model (object 4
  perspective, objects 5–9 orthographic), whereas the final model was trained on curves of the
  perspective camera.
- Reconstructions round off corners, peaks and mountains and are therefore slightly too small
  before the convention step.
- Some scripts select their batches in the code: `lightcurvegeneration.py` (batch 999),
  `fix_sdf.py` (`batch1/sample1`) and `generatepolygondata.py` (from batch 43). Adjust these
  settings before use.
- The submitted model was trained with the code of the challenge repository. The training code of
  the models with fewer input frames and of the run H_fourier_scratch is not included (see
  `TRAINING_RUNS.md`).
- Lightcurve simulation is limited by rendering resolution, surface sampling, computation time and
  storage capacity.
- Converting STL meshes to a sampled, truncated SDF representation can remove fine geometric
  details, and mesh repair may alter topology or remove small components.

## Use of AI Tools

Generative AI was used as a supporting tool throughout the development of this project:

- Until the submission to the challenge on 13 September 2026, the language model GPT-5.5 by OpenAI,
  through Campus-KI, the chat service of TU Dortmund based on KI:connect.nrw, for literature
  research and programming.
- From 13 September 2026, the AI assistant Claude by Anthropic for writing and debugging code for
  the second renderer, for changes to the training script, for the evaluation of the trained
  networks and the statistical comparisons, for the experiments after the submission (replacement
  of the binary curves, input curves and camera models) and for the figures, and for analysing training
  logs and evaluation results.

AI assistance was also used to discuss and better understand topics such as:

- signed distance functions (SDFs) and truncated SDFs,
- coordinate normalisation and scaling conventions,
- mesh voxelisation and voxel-based similarity measures,
- surface reconstruction using Marching Cubes,
- mesh cleaning, normal repair, watertightness and hole filling,
- silhouette projection and multi-view boundary comparisons,
- z-buffer-based visibility handling for concave objects,
- generation of synthetic asteroid-like geometries, including ellipsoids, convex hulls,
  contact-binary shapes, surface noise and craters.

AI tools were also used to support code documentation, translate comments and docstrings into
English, discuss possible implementation improvements, and identify potential edge cases or
inconsistencies in the processing pipeline.

The AI was used as a discussion and development aid, not as an autonomous source of final results.
All methodological decisions, parameter choices, dataset generation procedures, implementations,
experiments and evaluations were reviewed, adapted, tested and validated by the author.

In particular, all generated meshes, simulated lightcurves, trained neural networks, reconstruction
results and reported evaluation measures were produced with the project code and checked by the
author. AI-generated suggestions were not adopted automatically, but were critically assessed and
integrated only when they were consistent with the goals and technical requirements of the project.

## Challenge Context

The reconstructions were submitted on 13 September 2026. In the ranking published on 2 November
2026, the submission placed ninth of the nine teams. The method was developed further afterwards,
above all with the second renderer.

- Code submitted to the challenge:
  https://github.com/robschoe/Lightcurve-Inversion-FIPS-HAC-2026
- State after the submission:
  https://github.com/robschoe/Lightcurve-Inversion-FIPS-HAC-2026-after-deadline- (This repository)

## References and Acknowledgements

This project uses:

- the data and evaluation measures of the Helsinki Asteroid Challenge 2026 of the Finnish Inverse
  Problems Society,
- shape models from DAMIT, the Database of Asteroid Models from Inversion Techniques,
- PyTorch, trimesh, scikit-image (Marching Cubes), PyMeshFix, meshio, Open3D and Weights & Biases,
- signed distance function representations and positional encoding methods for neural implicit
  representations.
