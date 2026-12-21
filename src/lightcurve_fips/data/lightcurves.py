import numpy as np
import pandas as pd

def load_lightcurve(csv_path):
    """Load a lightcurve CSV: drop the frame column, keep the middle, top and bottom camera of each direction and divide each column by its mean."""

    data = pd.read_csv(csv_path, header=None)

    values = data.values.astype(np.float32)

    #Drop the first column, the frame index.
    values = values[:, 1:]

    if values.shape[1] != 28:
        raise ValueError(
            f"28 cameracolumns expected, got: {values.shape[1]}"
        )

    keep_indices = []

    for direction in range(7):
        start = direction * 4

        keep_indices.extend([
            #Middle camera.
            start,
            #Top camera.
            start + 2,
            #Bottom camera.
            start + 3,
        ])

    values = values[:, keep_indices]

    values = values / (
        values.mean(axis=0, keepdims=True) + 1e-8
    )

    return values
