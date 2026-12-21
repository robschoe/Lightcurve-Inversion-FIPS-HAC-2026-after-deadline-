import torch
import torch.nn as nn
import torch.nn.functional as F
from lightcurve_fips.models.sdf_decoder import SDFDecoder2
from lightcurve_fips.training.utils import fourier_encoding

class LightcurveEncoderResidual(nn.Module):
    """Lightcurve encoder of circular convolutions, dilated residual blocks, pooling and a latent projection."""

    def __init__(
        self,
        num_cameras,
        num_modalities=2,
        latent_dim=256,
        pool_length=16,
        dropout=0.05,
        use_first_derivative=False,
        use_second_derivative=False,
    ):
        """Create the input projection, the residual blocks and the latent projection."""

        super().__init__()

        self.num_cameras = num_cameras
        self.num_modalities = num_modalities
        self.use_first_derivative = use_first_derivative
        self.use_second_derivative = use_second_derivative

        n_feature_groups = 1

        if use_first_derivative:
            n_feature_groups += 1

        if use_second_derivative:
            n_feature_groups += 1

        input_channels = num_modalities * n_feature_groups * num_cameras

        self.input_projection = nn.Sequential(
            nn.Conv1d(
                input_channels,
                64,
                kernel_size=7,
                padding=3,
                padding_mode="circular",
                bias=False,
            ),
            nn.GroupNorm(
                num_groups=8,
                num_channels=64,
            ),
            nn.SiLU()
        )

        self.temporal_blocks = nn.Sequential(
            CircularResidualBlock(
                channels=64,
                kernel_size=7,
                dilation=1,
                dropout=dropout
            ),
            CircularResidualBlock(
                channels=64,
                kernel_size=7,
                dilation=2,
                dropout=dropout
            ),
            CircularResidualBlock(
                channels=64,
                kernel_size=7,
                dilation=4,
                dropout=dropout
            ),
            CircularResidualBlock(
                channels=64,
                kernel_size=7,
                dilation=8,
                dropout=dropout
            ),
            CircularResidualBlock(
                channels=64,
                kernel_size=7,
                dilation=16,
                dropout=dropout
            )
        )

        self.feature_projection = nn.Sequential(
            nn.Conv1d(
                64,
                128,
                kernel_size=1,
                bias=False,
            ),
            nn.GroupNorm(
                num_groups=8,
                num_channels=128,
            ),
            nn.SiLU()
        )

        self.pool = nn.AdaptiveAvgPool1d(pool_length)

        self.latent_projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * pool_length, 512),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(512, latent_dim),
        )

    def forward(self, lc):
        """Encode lightcurves [batch, modalities, cameras, frames] into latent codes."""

        batch_size, modalities, cameras, frames = lc.shape

        if modalities != self.num_modalities:
            raise ValueError(
                f"Expected {self.num_modalities} modalities, got {modalities}"
            )

        if cameras != self.num_cameras:
            raise ValueError(
                f"Expected {self.num_cameras} cameras, got {cameras}"
            )

        feature_groups = [lc]

        if self.use_first_derivative:
            first_derivative = 0.5 * (
                torch.roll(lc, shifts=-1, dims=-1)
                - torch.roll(lc, shifts=1, dims=-1)
            )

            feature_groups.append(first_derivative)

        if self.use_second_derivative:
            second_derivative = (
                torch.roll(lc, shifts=-1, dims=-1)
                - 2.0 * lc
                + torch.roll(lc, shifts=1, dims=-1)
            )

            feature_groups.append(second_derivative)

        #Shape [batches, modalities * feature_groups, cameras, frames].
        x = torch.cat(feature_groups, dim=1)

        #Shape [batches, modalities * feature_groups * cameras, frames].
        x = x.reshape(batch_size, -1, frames)

        x = self.input_projection(x)
        x = self.temporal_blocks(x)
        x = self.feature_projection(x)
        x = self.pool(x)

        return self.latent_projection(x)

class LightcurveSDFNet(nn.Module):
    """Lightcurve encoder with an SDF decoder (MLP or Fourier)."""

    def __init__(self, num_cameras, latent_dim=256, num_freqs=6, decoder="mlp", fourier=None, num_modalities=2):
        """Create the encoder and the chosen decoder."""

        super().__init__()

        self.encoder = LightcurveEncoderResidual(
            num_cameras=num_cameras,
            num_modalities=num_modalities,
            latent_dim=latent_dim
        )

        if decoder == "fourier":
            self.decoder = FourierDecoder(latent_dim=latent_dim, **(fourier or {}))
        else:
            self.decoder = SDFDecoder2(
                latent_dim=latent_dim,
                num_freqs=num_freqs
            )

    def forward(self, lc, points, radius):
        """Predict the SDF at the query points from the lightcurves and the radius."""

        latent = self.encoder(lc)
        sdf = self.decoder(latent, points, radius)
        return sdf

class LightcurveToVoxelNet(nn.Module):
    """Network that predicts a voxel grid from lightcurves and the radius."""

    def __init__(self, num_cameras, frames, resolution=32):
        """Create the lightcurve encoder, the linear layer and the 3D decoder."""

        super().__init__()

        self.resolution = resolution

        self.encoder = nn.Sequential(
            nn.Conv1d(num_cameras, 64, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(64),
            nn.Flatten()
        )

        self.fc = nn.Sequential(
            nn.Linear(128 * 64 + 1, 256 * 4 * 4 * 4),
            nn.ReLU()
        )

        self.decoder = nn.Sequential(
            #8^3 voxels.
            nn.ConvTranspose3d(256,128,4,stride=2,padding=1),
            nn.ReLU(),
            #16^3 voxels.
            nn.ConvTranspose3d(128,64,4,stride=2,padding=1),
            nn.ReLU(),
            #32^3 voxels.
            nn.ConvTranspose3d(64,32,4,stride=2,padding=1),
            nn.ReLU(),
            #32^3 -> 64^3 voxels.
            nn.ConvTranspose3d(32, 16, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv3d(16, 1, 3, padding=1)
        )

    def forward(self, x, radius):
        """Predict voxel logits from the lightcurves and the radius."""

        x = self.encoder(x)

        radius= radius.view(-1,1)

        x=torch.cat([x,radius], dim=1)

        x = self.fc(x)
        x = x.view(-1,256,4,4,4)
        x = self.decoder(x)
        x = x.squeeze(1)
        return x


class PerCameraLightcurveEncoder(nn.Module):
    """Encoder of the lightcurve of each camera separately."""

    def __init__(self, feature_dim=128):
        """Create the convolutions of the per-camera encoder."""

        super().__init__()

        self.net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3),
            nn.SiLU(),

            nn.Conv1d(32, 64, kernel_size=7, padding=3),
            nn.SiLU(),

            nn.Conv1d(64, feature_dim, kernel_size=7, padding=3),
            nn.SiLU(),

            nn.AdaptiveAvgPool1d(1),
            nn.Flatten()
        )

    def forward(self, lc):
        """Encode the lightcurve of each camera into one feature vector."""

        B, C, T = lc.shape

        x = lc.reshape(B * C, 1, T)

        features = self.net(x)

        return features.reshape(B, C, -1)

class CameraSetEncoder(nn.Module):
    """Transformer encoder over the camera tokens with a latent projection."""

    def __init__(
        self,
        input_dim,
        latent_dim=256,
        hidden_dim=256,
        n_heads=8,
        n_layers=4
    ):
        """Create the input projection, the transformer and the latent projection."""

        super().__init__()

        self.input_proj = nn.Linear(input_dim, hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers
        )

        self.to_latent = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, latent_dim),
            nn.SiLU()
        )

    def forward(self, camera_tokens):
        """Encode the camera tokens into a latent code."""

        x = self.input_proj(camera_tokens)

        x = self.transformer(x)

        x = x.mean(dim=1)

        return self.to_latent(x)

class GeometryAwareLightcurveEncoder(nn.Module):
    """Encoder that combines the features of each camera with its viewing direction."""

    def __init__(
        self,
        num_cameras=28,
        lightcurve_feature_dim=128,
        latent_dim=256,
        camera_freqs=4
    ):
        """Create the per-camera encoder and the camera set encoder."""

        super().__init__()

        self.num_cameras = num_cameras
        self.camera_freqs = camera_freqs

        self.lightcurve_encoder = PerCameraLightcurveEncoder(
            feature_dim=lightcurve_feature_dim
        )

        camera_geom_dim = 3 + 2 * camera_freqs * 3

        self.camera_encoder = CameraSetEncoder(
            input_dim=lightcurve_feature_dim + camera_geom_dim,
            latent_dim=latent_dim,
            hidden_dim=256,
            n_heads=8,
            n_layers=4
        )

    def forward(self, lc, camera_dirs):
        """Encode the lightcurves and the camera directions into a latent code."""

        B, C, T = lc.shape

        if C != self.num_cameras:
            raise ValueError(
                f"Expected {self.num_cameras} cameras, got {C}"
            )

        lc_features = self.lightcurve_encoder(lc)

        if camera_dirs.dim() == 2:
            camera_dirs = camera_dirs.unsqueeze(0).expand(B, -1, -1)

        camera_dirs = camera_dirs.to(
            device=lc.device,
            dtype=lc.dtype
        )

        camera_geom = fourier_encoding(
            camera_dirs,
            num_freqs=self.camera_freqs
        )

        camera_tokens = torch.cat(
            [lc_features, camera_geom],
            dim=-1
        )

        latent = self.camera_encoder(camera_tokens)

        return latent

class CircularResidualBlock(nn.Module):
    """Residual block of two circular dilated convolutions with group normalization."""

    def __init__(
        self,
        channels,
        kernel_size=7,
        dilation=1,
        dropout=0.0
    ):
        """Create the convolutions, normalizations, activation and dropout."""

        super().__init__()

        padding = (
            (kernel_size - 1) * dilation
        ) // 2

        self.conv1 = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=padding,
            padding_mode="circular",
            bias=False,
        )

        self.norm1 = nn.GroupNorm(
            num_groups=8,
            num_channels=channels
        )

        self.conv2 = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=padding,
            padding_mode="circular",
            bias=False,
        )

        self.norm2 = nn.GroupNorm(
            num_groups=8,
            num_channels=channels
        )

        self.dropout = nn.Dropout1d(dropout)
        self.act = nn.SiLU()

    def forward(self, x):
        """Apply the block with its skip connection."""

        residual = x

        x = self.conv1(x)
        x = self.norm1(x)
        x = self.act(x)

        x = self.dropout(x)

        x = self.conv2(x)
        x = self.norm2(x)

        return self.act(x + residual)

class LightcurveEncoder(nn.Module):
    """Lightcurve encoder of plain circular convolutions without residual blocks."""

    def __init__(
        self,
        num_cameras,
        num_modalities=2,
        latent_dim=256
    ):
        """Create the convolutions, the pooling and the latent projection."""

        super().__init__()

        self.num_cameras = num_cameras
        self.num_modalities = num_modalities

        input_channels = num_modalities * num_cameras

        self.net = nn.Sequential(
            nn.Conv1d(input_channels,64,kernel_size=7,padding=3,padding_mode="circular"),
            nn.SiLU(),

            nn.Conv1d(64,128,kernel_size=7,padding=3,padding_mode="circular"),
            nn.SiLU(),

            nn.Conv1d(128,256,kernel_size=7,padding=3,padding_mode="circular"),
            nn.SiLU(),

            nn.Conv1d(256,256,kernel_size=7,padding=3,padding_mode="circular"),
            nn.SiLU(),

            nn.AdaptiveAvgPool1d(16),
            nn.Flatten(),

            nn.Linear(256 * 16, latent_dim),
            nn.SiLU()
        )

    def forward(self, lc):
        """Encode lightcurves [batch, modalities, cameras, frames] into latent codes."""

        if lc.ndim != 4:
            raise ValueError(
                "Expected shape [batch, modalities, cameras, frames], "
                f"got: {tuple(lc.shape)}"
            )

        batch_size, modalities, cameras, frames = lc.shape

        if modalities != self.num_modalities:
            raise ValueError(
                f"Expected {self.num_modalities} modalities, "
                f"got: {modalities}"
            )

        if cameras != self.num_cameras:
            raise ValueError(
                f"Expected {self.num_cameras} cameras, "
                f"got: {cameras}"
            )

        lc = lc.reshape(
            batch_size,
            modalities * cameras,
            frames
        )

        return self.net(lc)

def circular_first_difference(x):
    """Return the central first difference along the frame dimension with circular boundary."""
    return 0.5 * (
        torch.roll(x, shifts=-1, dims=-1)
        - torch.roll(x, shifts=1, dims=-1)
    )

def circular_second_difference(x):
    """Return the second difference along the frame dimension with circular boundary."""
    return (
        torch.roll(x, shifts=-1, dims=-1)
        - 2.0 * x
        + torch.roll(x, shifts=1, dims=-1)
    )

def axis_basis(t, K, L):
    """Return the real Fourier basis 1, cos(pi k t / L), sin(pi k t / L) for k = 1..K."""

    k = torch.arange(1, K + 1, device=t.device, dtype=t.dtype)
    arg = torch.pi / L * t[..., None] * k
    return torch.cat([torch.ones_like(t)[..., None], torch.cos(arg), torch.sin(arg)], -1)


class FourierDecoder(nn.Module):
    """Decoder that predicts the Fourier coefficients of the truncated SDF on the periodic box [-L, L)^3."""

    def __init__(self, latent_dim=256, K=12, L=1.25, grid=64, hidden=512, decay=1.0, out_act="tanh"):
        """Create the coefficient head and the damping of the high frequencies."""

        super().__init__()
        self.K, self.L, self.grid, self.use_tanh = K, L, grid, out_act == "tanh"
        n = 2 * K + 1
        #Wave numbers in the order of axis_basis: 0, cos 1..K, sin 1..K.
        k = torch.cat([torch.zeros(1), torch.arange(1, K + 1), torch.arange(1, K + 1)]).float()
        k_norm = (k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2).sqrt()
        #Damp high frequencies, so that training starts from smooth shapes.
        self.register_buffer("scale", (1.0 + k_norm) ** -decay)
        self.head = nn.Sequential(nn.Linear(latent_dim + 1, hidden), nn.SiLU(), nn.Linear(hidden, n ** 3))
        t = torch.linspace(-L, L, grid + 1)[:-1]
        self.register_buffer("basis", axis_basis(t, K, L))

    def coefficients(self, latent, radius):
        """Return the Fourier coefficients for a batch of latent codes and radii."""

        n = 2 * self.K + 1
        c = self.head(torch.cat([latent, radius.reshape(-1, 1).to(latent.dtype)], -1)).view(-1, n, n, n)
        return c * self.scale

    def grid_values(self, c, basis=None):
        """Evaluate the series on a grid of shape (B, G, G, G), indexed [x, y, z]."""

        B = self.basis if basis is None else basis
        v = torch.einsum("nabc,zc->nabz", c, B)
        v = torch.einsum("nabz,yb->nayz", v, B)
        return torch.einsum("nayz,xa->nxyz", v, B)

    def forward(self, latent, points, radius):
        """Evaluate the field at the points through the periodic training grid and trilinear interpolation."""

        #Sums over 15k basis functions: keep them in float32 even under autocast.
        with torch.autocast(device_type=latent.device.type, enabled=False):
            c = self.coefficients(latent.float(), radius.float())
            #Shape (B, 1, z, y, x).
            vol = self.grid_values(c).permute(0, 3, 2, 1)[:, None]
            G, L = self.grid, self.L
            u = (points.float() + L) * G / (2 * L) * 2 / (G - 1) - 1
            out = F.grid_sample(vol, u[:, :, None, None, :], mode="bilinear",
                                padding_mode="border", align_corners=True).view(points.shape[0], -1)
        return torch.tanh(out) if self.use_tanh else out

    @torch.no_grad()
    def reconstruct(self, latent, radius, resolution=256, bound=1.1):
        """Evaluate the series exactly on a reconstruction grid, indexed [x, y, z]."""

        t = torch.linspace(-bound, bound, resolution, device=latent.device)
        v = self.grid_values(self.coefficients(latent.float(), radius.float()), axis_basis(t, self.K, self.L))
        return torch.tanh(v) if self.use_tanh else v
