"""Train LightcurveSDFNet on the binary and intensity lightcurves of the dataset.

Every setting can be set by an environment variable of the same name (RUN_NAME, DECODER, EPOCHS, LR,
INIT, RESUME, AUGMENT, SURFACE_WEIGHT, NUM_FREQS, LC_CACHE_ALT, ALT_PROB, INIT_SEED, ...).

Usage:
    RUN_NAME=G_blender DECODER=mlp EPOCHS=600 LR=5e-5 INIT= LC_CACHE_ALT= python scripts/trainnet_sdf.py
"""

import torch
from torch.utils.data import DataLoader, Subset
import time
import sys
import numpy as np
from pathlib import Path
import torch.nn.functional as F
import wandb
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lightcurve_fips.data.datasets import AsteroidSDFPointDatasetCombined
from lightcurve_fips.models.lightcurve_encoder import LightcurveSDFNet
from lightcurve_fips.evaluation.evaluate import evaluate_geometry

start = time.time()
start2=start

R_max = 6

import os
#Every setting below can be overridden by an environment variable of the same name.
RUN_NAME = os.environ.get("RUN_NAME", "H_fourier")
AUGMENT = os.environ.get("AUGMENT", "1") == "1"
EPOCHS = int(os.environ.get("EPOCHS", 100))
BEST_VOXEL = -float("inf")
WANDB_RUN_ID = os.environ.get("WANDB_RUN_ID") or None
#Weight of the points near the surface.
SURFACE_WEIGHT = float(os.environ.get("SURFACE_WEIGHT", 5.0))
LR = float(os.environ.get("LR", 2e-5))
INIT = os.environ.get("INIT", "checkpoints/sdf/best_by_voxel_score_G_blender.pth")
NUM_FREQS = int(os.environ.get("NUM_FREQS", 8))
#Lightcurve cache of the second camera model.
LC_CACHE_ALT = os.environ.get("LC_CACHE_ALT", "data/lc_cache_ortho.npy") or None
#Share of the samples with the second camera model, 0 = off.
ALT_PROB = float(os.environ.get("ALT_PROB", 0.0))
#Seed of the weights and the batch order; unset = random.
INIT_SEED = os.environ.get("INIT_SEED")
if INIT_SEED:
    torch.manual_seed(int(INIT_SEED))

#Decoder: "mlp" or "fourier".
DECODER = os.environ.get("DECODER", "fourier")
FOURIER = {"K": int(os.environ.get("FOURIER_K", 12)), "L": 1.25, "grid": int(os.environ.get("FOURIER_GRID", 64)),
           "hidden": 512, "decay": float(os.environ.get("FOURIER_DECAY", 1.0)), "out_act": "tanh"}
HEAD_LR = float(os.environ.get("HEAD_LR", 1e-4))
#Epochs with frozen encoder when INIT is an SDF checkpoint.
FREEZE_EPOCHS = int(os.environ.get("FREEZE_EPOCHS", 0))
MARGIN_FRAC = float(os.environ.get("MARGIN_FRAC", 0.05))
def margin_points(batch, n, inner=1.15, outer=1.2, device="cpu"):
    """Return uniform points with inner <= max(|x|, |y|, |z|) <= outer, all outside the unit box."""

    p = (torch.rand(batch, n, 3, device=device) * 2 - 1) * outer
    axis = torch.randint(0, 3, (batch, n, 1), device=device)
    face = inner + (outer - inner) * torch.rand(batch, n, 1, device=device)
    face = face * (torch.randint(0, 2, (batch, n, 1), device=device) * 2 - 1)
    return p.scatter(2, axis, face)

RESUME = os.environ.get("RESUME", "")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_cuda = device.type == "cuda"

if use_cuda:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

print(f"Using device: {device}")

dataset_train = AsteroidSDFPointDatasetCombined(
    "data/dataset",
    n_points=8192,
    max_samples=None,
    random_sampling=True,
    augment=AUGMENT,
    lc_cache="data/lc_cache.npy",
    lc_cache_alt=LC_CACHE_ALT,
    alt_prob=ALT_PROB,
)

dataset_val = AsteroidSDFPointDatasetCombined(
    "data/dataset",
    n_points=8192,
    max_samples=None,
    random_sampling=False,
    lc_cache="data/lc_cache.npy",
)

val_fraction = 0.1

n_total = len(dataset_train)

if len(dataset_val) != n_total:
    raise RuntimeError(
        "Train and validation dataset lengths differ."
    )

n_val = int(n_total * val_fraction)
n_train = n_total - n_val

#Use a fixed seed to keep the split between training and validation reproducible.
generator = torch.Generator().manual_seed(42)

all_indices = torch.randperm(
    n_total,
    generator=generator,
).tolist()

train_indices = all_indices[:n_train]
val_indices = all_indices[n_train:]

train_dataset = Subset(
    dataset_train,
    train_indices,
)

val_dataset = Subset(
    dataset_val,
    val_indices,
)

#Use a small validation subset for the expensive mesh reconstruction.
geometry_val_count = min(20, len(val_dataset))

geometry_val_indices = val_dataset.indices[:geometry_val_count]

geometry_val_folders = [
    dataset_val.samples[i]["folder"]
    for i in geometry_val_indices
]

TRAIN_BATCH_SIZE = 256

train_loader = DataLoader(
    train_dataset,
    batch_size=TRAIN_BATCH_SIZE,
    shuffle=True,
    num_workers=16,
    pin_memory=True,
    persistent_workers=True,
    prefetch_factor=2,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=TRAIN_BATCH_SIZE,
    shuffle=False,
    num_workers=16,
    pin_memory=True,
    persistent_workers=True,
    prefetch_factor=2,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "sdf"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

model = LightcurveSDFNet(num_cameras=21, latent_dim=256, num_freqs=NUM_FREQS, decoder=DECODER, fourier=FOURIER).to(device)
if INIT and not RESUME:
    init = torch.load(PROJECT_ROOT / INIT, map_location=device, weights_only=False)
    if list(init["val_indices"]) != list(val_indices):
        raise RuntimeError("INIT checkpoint has a different train/val split.")
    state = init["model_state_dict"]
    if DECODER == "fourier":
        state = {k: v for k, v in state.items() if k.startswith("encoder.")}
    model.load_state_dict(state, strict=DECODER != "fourier")
    print(f"Initialized from {INIT} (epoch {init['epoch']})")
head_params = [p for n, p in model.named_parameters() if n.startswith("decoder.")]
encoder_params = [p for n, p in model.named_parameters() if not n.startswith("decoder.")]
optimizer = torch.optim.AdamW(
    [{"params": encoder_params, "lr": LR},
     {"params": head_params, "lr": HEAD_LR if DECODER == "fourier" else LR}],
    weight_decay=1e-5,
)
#Lower the learning rate with a cosine schedule to 1e-6 over EPOCHS epochs.
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
start_epoch = 0
best_geometry_voxel_score = -float("inf")

if RESUME:
    checkpoint = torch.load(PROJECT_ROOT / RESUME, map_location=device, weights_only=False)
    if list(checkpoint["val_indices"]) != list(val_indices):
        raise RuntimeError("Checkpoint has a different train/val split.")
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    start_epoch = checkpoint["epoch"] + 1
    best_geometry_voxel_score = checkpoint.get("best_voxel_score", BEST_VOXEL)
    print(f"Resuming {RUN_NAME} at epoch {start_epoch}, lr {optimizer.param_groups[0]['lr']:.2e}, "
          f"best {best_geometry_voxel_score:.4f}")

run = wandb.init(
    project="lightcurve-asteroid-reconstruction",
    name=RUN_NAME,
    id=WANDB_RUN_ID,
    resume="allow",

    config={
        "model": "LightcurveSDFNet",
        "representation": "truncated_sdf",
        "num_cameras": 21,
        "num_modalities": 2,
        "latent_dim": 256,
        "num_freqs": NUM_FREQS,
        "n_points": 8192,
        "batch_size": TRAIN_BATCH_SIZE,
        "learning_rate": LR,
        "surface_weight": SURFACE_WEIGHT,
        "surface_threshold": 0.2,
        "R_max": R_max,
        "optimizer": "Adam",
        "mixed_precision": "bfloat16" if use_cuda else "disabled",
        "train_fraction": 1.0 - val_fraction,
        "validation_fraction": val_fraction,
        "split_seed": 42,
        "augment": AUGMENT,
        "scheduler": "cosine", 
        "epochs": EPOCHS,
        "init": INIT,
        "decoder": DECODER,
        "fourier": FOURIER if DECODER == "fourier" else None,
        "head_lr": HEAD_LR,
        "freeze_epochs": FREEZE_EPOCHS,
        "margin_frac": MARGIN_FRAC,
        "init_seed": INIT_SEED,
        "lc_cache_alt": LC_CACHE_ALT,
        "alt_prob": ALT_PROB,
    }
)

run.config.update({"checkpoint_loaded": bool(RESUME), "start_epoch": start_epoch}, allow_val_change=True)


for epoch in range(start_epoch, EPOCHS):
    model.train()
    if DECODER == "fourier" and FREEZE_EPOCHS:
        for p in model.encoder.parameters():
            p.requires_grad_(epoch >= FREEZE_EPOCHS)
    total_loss = torch.zeros((), device=device)
    total_raw_loss = torch.zeros((), device=device)

    if use_cuda:
        torch.cuda.synchronize()

    epoch_start = time.time()

    data_time = 0.0; t_last = time.time()

    for batch_idx, (lc, points, sdf, radius) in enumerate(train_loader):
        data_time += time.time() - t_last
        lc = lc.to(device, non_blocking=use_cuda)
        points = points.to(device, non_blocking=use_cuda)
        sdf = sdf.to(device, non_blocking=use_cuda)
        radius = radius.to(device, non_blocking=use_cuda)
        if DECODER == "fourier" and MARGIN_FRAC > 0:
            m = int(points.shape[1] * MARGIN_FRAC)
            points = torch.cat([points, margin_points(points.shape[0], m, device=device)], 1)
            sdf = torch.cat([sdf, sdf.new_full((sdf.shape[0], m), -1.0)], 1)

        optimizer.zero_grad(set_to_none=True)
        
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=use_cuda
        ):
            pred_sdf = model(lc, points, radius)

            loss_raw = F.smooth_l1_loss(
                pred_sdf,
                sdf,
                beta=0.1,
                reduction="none"
            )

            #Give samples near the zero level a higher training weight.
            weights = 1.0 + SURFACE_WEIGHT * (torch.abs(sdf) < 0.2).float()
            sdf_loss = (
                weights * loss_raw
            ).sum() / weights.sum().clamp_min(1e-8)


        sdf_loss.backward()
        #Limit unusually large gradients for a more stable optimization.
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )
        optimizer.step()

        total_loss += sdf_loss.detach()
        total_raw_loss += loss_raw.mean().detach()

        if batch_idx % 10 == 0:
            wandb.log({
                "train/batch_weighted_sdf_loss": sdf_loss.item(),
                "train/batch_raw_sdf_loss": loss_raw.mean().item(),
                "train/gradient_norm": float(gradient_norm),
                "train/learning_rate": optimizer.param_groups[0]["lr"],
                "epoch": epoch,
            })
        t_last = time.time()

    model.eval()

    val_weighted_loss_sum = torch.zeros(
        (),
        device=device
    )

    val_raw_loss_sum = torch.zeros(
        (),
        device=device
    )

    calib = torch.zeros(5, device=device)

    with torch.inference_mode():
        for lc, points, sdf, radius in val_loader:
            lc = lc.to(device, non_blocking=use_cuda)
            points = points.to(device, non_blocking=use_cuda)
            sdf = sdf.to(device, non_blocking=use_cuda)
            radius = radius.to(device, non_blocking=use_cuda)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=use_cuda
            ):
                pred_sdf = model(lc, points, radius)

                val_loss_raw = F.smooth_l1_loss(
                    pred_sdf,
                    sdf,
                    beta=0.1,
                    reduction="none"
                )

                #Validation loss with the same weights as in training.
                weights = 1.0 + SURFACE_WEIGHT * (sdf.abs() < 0.2).float()

                val_loss = (
                    weights * val_loss_raw
                ).sum() / weights.sum().clamp_min(1e-8)

                val_raw_loss = val_loss_raw.mean()

            val_weighted_loss_sum += val_loss.item()
            val_raw_loss_sum += val_raw_loss.item()

            inside, outside = sdf >= 0.5, sdf <= -0.5
            calib += torch.stack([
                (inside & (pred_sdf < 0)).sum().float(), inside.sum().float(),
                (outside & (pred_sdf > 0)).sum().float(), outside.sum().float(),
                (pred_sdf.float() * inside).sum(),
            ])

    mean_train_loss = (
        total_loss / len(train_loader)
    ).item()

    mean_train_raw_loss = (
        total_raw_loss / len(train_loader)
    ).item()

    mean_val_loss = (
        val_weighted_loss_sum / len(val_loader)
    ).item()

    mean_val_raw_loss = (
        val_raw_loss_sum / len(val_loader)
    ).item()

    scheduler.step()

    eval_every = 10

    #Reconstruct meshes only sparingly, since it is costly.
    if epoch % eval_every == 0:
        eval_sdf_resolution = 64
        geometry_metrics = evaluate_geometry(
            model=model,
            sample_folders=geometry_val_folders,
            device=device,
            r_max=R_max,

            sdf_resolution=eval_sdf_resolution,
            voxel_resolution=128,
            projection_resolution=128,

            output_dir=PROJECT_ROOT / "validation_reconstructions" / RUN_NAME / f"epoch_{epoch}"
        )

        print(
            f"Geometry validation | "
            f"Voxel: {geometry_metrics['voxel_score']:.4f} | "
            f"Side view: {geometry_metrics['side_view_score']:.4f} | "
            f"Evaluated: {geometry_metrics['n_evaluated']} | "
            f"Skipped: {geometry_metrics['n_skipped']}| "
            f"Real_Voxel1: {geometry_metrics['real_voxel1']}| "
            f"Real_Voxel2: {geometry_metrics['real_voxel2']}"
        )

        wandb.log({
            "epoch": epoch,
            "geometry_val/voxel_score": geometry_metrics["voxel_score"],
            "geometry_val/side_view_score": geometry_metrics["side_view_score"],
            "geometry_val/n_evaluated": geometry_metrics["n_evaluated"],
            "geometry_val/n_skipped": geometry_metrics["n_skipped"],
            "geometry_val/real_voxel1": geometry_metrics['real_voxel1'],
            "geometry_val/real_voxel2": geometry_metrics['real_voxel2'],
        })

        current_voxel_score = geometry_metrics["voxel_score"]

        if np.isfinite(current_voxel_score):
            #Save the model with the best reconstruction voxel score.
            if current_voxel_score > best_geometry_voxel_score:
                best_geometry_voxel_score = current_voxel_score

                best_path = CHECKPOINT_DIR / f"best_by_voxel_score_{RUN_NAME}.pth"

                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),

                    "train_indices": train_dataset.indices,
                    "val_indices": val_dataset.indices,

                    "num_cameras": 21,
                    "num_modalities": 2,
                    "latent_dim": 256,
                    "num_freqs": NUM_FREQS,
                    "n_points": 8192,
                    "batch_size": TRAIN_BATCH_SIZE,
                    "surface_weight": SURFACE_WEIGHT,
                    "surface_threshold": 0.2,
                    "R_max": R_max,
                    "best_voxel_score": best_geometry_voxel_score,
                    "decoder": DECODER,
                    **{f"fourier_{k}": v for k, v in FOURIER.items()},
                }, best_path)

                print(
                    f"New best geometry checkpoint saved: "
                    f"voxel_score={current_voxel_score:.4f}"
                )

                wandb.log({
                    "geometry_val/best_voxel_score":
                        best_geometry_voxel_score
                })

    wandb.log({
        "epoch": epoch,

        "train/epoch_weighted_sdf_loss": mean_train_loss,
        "train/epoch_raw_sdf_loss": mean_train_raw_loss,

        "val/epoch_weighted_sdf_loss": mean_val_loss,
        "val/epoch_raw_sdf_loss": mean_val_raw_loss,

        "val/inside_wrong_frac": (calib[0] / calib[1].clamp_min(1)).item(),
        "val/outside_wrong_frac": (calib[2] / calib[3].clamp_min(1)).item(),
        "val/inside_mean_pred": (calib[4] / calib[1].clamp_min(1)).item(),

        "train/learning_rate": optimizer.param_groups[0]["lr"],
    })

    if use_cuda:
        torch.cuda.synchronize()

    epoch_time = time.time() - epoch_start

    if epoch % 10 == 0 or epoch == EPOCHS - 1:
        checkpoint_path = CHECKPOINT_DIR / RUN_NAME / f"checkpoint{epoch}_{RUN_NAME}.pth"
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),

            "train_indices": train_dataset.indices,
            "val_indices": val_dataset.indices,

            "num_cameras": 21,
            "num_modalities": 2,
            "latent_dim": 256,
            "num_freqs": NUM_FREQS,
            "n_points": 8192,
            "batch_size": TRAIN_BATCH_SIZE,
            "surface_weight": SURFACE_WEIGHT,
            "surface_threshold": 0.2,
            "R_max": R_max,
            "best_voxel_score": best_geometry_voxel_score,
            "decoder": DECODER,
            **{f"fourier_{k}": v for k, v in FOURIER.items()},
        }, checkpoint_path)

        print(f"Checkpoint saved: {checkpoint_path}")

        artifact = wandb.Artifact(
            name=f"{RUN_NAME}-epoch-{epoch}",
            type="model",
            metadata={
                "epoch": epoch,
                "weighted_sdf_loss": mean_train_loss,
                "raw_sdf_loss": mean_train_raw_loss,
                "latent_dim": 256,
                "num_freqs": NUM_FREQS,
                "n_points": 8192,
            }
        )

        artifact.add_file(str(checkpoint_path))
        wandb.log_artifact(artifact)
    print(
        f"Epoch {epoch}: "
        f"weighted loss = {mean_train_loss:.6f}, "
        f"raw loss = {mean_train_raw_loss:.6f}, "
        f"time = {epoch_time:.2f} s, "
        f"data wait = {data_time:.0f} s, "
        f"val inside wrong = {(calib[0] / calib[1].clamp_min(1)).item():.3f}"
    )

wandb.finish()
