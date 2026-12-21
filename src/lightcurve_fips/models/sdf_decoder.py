import torch
import torch.nn as nn
from lightcurve_fips.training.utils import positional_encoding

class SDFDecoder(nn.Module):
    """MLP decoder of the SDF from the latent code, the encoded point and the radius."""

    def __init__(self, latent_dim=256, num_freqs=6):
        """Create the layers of the decoder."""

        super().__init__()

        self.num_freqs = num_freqs

        point_dim = 3 + 2 * num_freqs * 3

        self.net = nn.Sequential(
            nn.Linear(latent_dim + point_dim + 1, 512),
            nn.SiLU(),

            nn.Linear(512, 512),
            nn.SiLU(),

            nn.Linear(512, 512),
            nn.SiLU(),

            nn.Linear(512, 256),
            nn.SiLU(),

            nn.Linear(256, 1)
        )

    def forward(self, latent, points, radius):
        """Predict the SDF at the query points."""

        B, N, _ = points.shape

        if radius.dim() == 0:
            radius = radius.unsqueeze(0)

        radius = radius.view(B)

        points_enc = positional_encoding(points, self.num_freqs)

        latent_expanded = latent[:, None, :].expand(-1, N, -1)
        radius_expanded = radius[:, None, None].expand(-1, N, 1)

        x = torch.cat(
            [latent_expanded, points_enc, radius_expanded],
            dim=-1
        )

        sdf = self.net(x)

        return sdf.squeeze(-1)

class SDFDecoder2(nn.Module):
    """MLP decoder of the SDF with a skip connection of its input to the third layer."""

    def __init__(self, latent_dim=256, num_freqs=6):
        """Create the layers of the decoder."""

        super().__init__()

        self.num_freqs = num_freqs
        point_dim = 3 + 2 * num_freqs * 3

        input_dim = latent_dim + point_dim + 1

        self.fc1 = nn.Linear(input_dim, 512)
        self.fc2 = nn.Linear(512, 512)

        self.fc3 = nn.Linear(512 + input_dim, 512)

        self.fc4 = nn.Linear(512, 256)
        self.out = nn.Linear(256, 1)

        self.act = nn.SiLU()

    def forward(self, latent, points, radius):
        """Predict the SDF at the query points."""

        B, N, _ = points.shape

        radius = radius.view(B)

        points_enc = positional_encoding(points, self.num_freqs)

        latent_expanded = latent[:, None, :].expand(-1, N, -1)
        radius_expanded = radius[:, None, None].expand(-1, N, 1)

        #Shape (B, N, latent_dim + point_dim + 1).
        x0 = torch.cat(
            [latent_expanded, points_enc, radius_expanded],
            dim=-1
        )

        h = self.act(self.fc1(x0))
        h = self.act(self.fc2(h))

        #Skip connection.
        h = torch.cat([h, x0], dim=-1)

        h = self.act(self.fc3(h))
        h = self.act(self.fc4(h))

        sdf = self.out(h)

        return sdf.squeeze(-1)

class FiLMSDFDecoder(nn.Module):
    """SDF decoder whose layers are modulated by the latent code (FiLM)."""

    def __init__(self, latent_dim=256, num_freqs=6, hidden_dim=512):
        """Create the layers and the FiLM modulations of the decoder."""

        super().__init__()

        self.num_freqs = num_freqs

        point_dim = 3 + 2 * num_freqs * 3
        input_dim = point_dim + 1

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, hidden_dim)

        self.out = nn.Linear(hidden_dim, 1)

        self.film1 = nn.Linear(latent_dim, 2 * hidden_dim)
        self.film2 = nn.Linear(latent_dim, 2 * hidden_dim)
        self.film3 = nn.Linear(latent_dim, 2 * hidden_dim)
        self.film4 = nn.Linear(latent_dim, 2 * hidden_dim)

        self.act = nn.SiLU()

    def apply_film(self, x, latent, film_layer):
        """Scale and shift the features with parameters predicted from the latent code."""

        gamma_beta = film_layer(latent)

        gamma, beta = torch.chunk(
            gamma_beta,
            chunks=2,
            dim=-1
        )

        gamma = gamma[:, None, :]
        beta = beta[:, None, :]

        return gamma * x + beta

    def forward(self, latent, points, radius):
        """Predict the SDF at the query points."""

        B, N, _ = points.shape

        points_enc = positional_encoding(points, self.num_freqs)

        radius = radius.view(B, 1, 1).expand(-1, N, 1)

        x = torch.cat([points_enc, radius], dim=-1)

        h = self.fc1(x)
        h = self.apply_film(h, latent, self.film1)
        h = self.act(h)

        h = self.fc2(h)
        h = self.apply_film(h, latent, self.film2)
        h = self.act(h)

        h = self.fc3(h)
        h = self.apply_film(h, latent, self.film3)
        h = self.act(h)

        h = self.fc4(h)
        h = self.apply_film(h, latent, self.film4)
        h = self.act(h)

        return self.out(h).squeeze(-1)

class VolumeDecoder3D(nn.Module):
    """Decoder of a 64^3 voxel grid from the latent code and the radius with 3D transposed convolutions."""

    def __init__(self, latent_dim=256, base_channels=256):
        """Create the linear layer and the upsampling convolutions."""

        super().__init__()

        self.fc = nn.Sequential(
            nn.Linear(latent_dim + 1, base_channels * 4 * 4 * 4),
            nn.SiLU(),
        )

        self.net = nn.Sequential(
            #4^3 -> 8^3 voxels.
            nn.ConvTranspose3d(
                base_channels,
                128,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.GroupNorm(8, 128),
            nn.SiLU(),

            #8^3 -> 16^3 voxels.
            nn.ConvTranspose3d(
                128,
                64,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.GroupNorm(8, 64),
            nn.SiLU(),

            #16^3 -> 32^3 voxels.
            nn.ConvTranspose3d(
                64,
                32,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.GroupNorm(8, 32),
            nn.SiLU(),

            #32^3 -> 64^3 voxels.
            nn.ConvTranspose3d(
                32,
                1,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
        )

        self.base_channels = base_channels

    def forward(self, latent, radius):
        """Predict the voxel logits."""

        B = latent.shape[0]

        radius = radius.reshape(B, 1)
        x = torch.cat([latent, radius], dim=-1)

        x = self.fc(x)
        x = x.reshape(B, self.base_channels, 4, 4, 4)

        return self.net(x).squeeze(1)
