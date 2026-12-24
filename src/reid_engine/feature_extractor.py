

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# Locate the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Register the cloned Torchreid repository before importing it.
TORCHREID_PATH = PROJECT_ROOT / "external" / "deep-person-reid"

if not TORCHREID_PATH.exists():
    raise FileNotFoundError(
        f"Torchreid repository not found: {TORCHREID_PATH}"
    )

sys.path.insert(0, str(TORCHREID_PATH))

from torchreid.utils import FeatureExtractor

from src.infrastructure.config.config_manager import ConfigManager


class OSNetFeatureExtractor:
    """Extract normalized person appearance features using OSNet."""


    def __init__(self):
        config = ConfigManager().reid["reid"]

        self.model_name = config["model"]["name"]
        self.device = config["model"]["device"]

        self.weights_path = (
            PROJECT_ROOT / config["model"]["weights_path"]
        )

        self.batch_size = config["extraction"]["batch_size"]
        self.normalize = config["extraction"]["normalize"]

        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable.")

        if not self.weights_path.is_file():
            raise FileNotFoundError(
                f"OSNet weights not found: {self.weights_path}"
            )

        if self.batch_size <= 0:
            raise ValueError("Batch size must be positive.")

        self.extractor = FeatureExtractor(
            model_name=self.model_name,
            model_path=str(self.weights_path),
            image_size=(
                config["extraction"]["input_height"],
                config["extraction"]["input_width"],
            ),
            device=self.device,
            verbose=False,
        )


    def extract(self, crops: list[np.ndarray]) -> np.ndarray:
        """Extract one 512-dimensional feature vector per person crop."""

        if not crops:
            raise ValueError("At least one person crop is required.")

        for index, crop in enumerate(crops):
            if not isinstance(crop, np.ndarray):
                raise TypeError(f"Crop {index} must be a NumPy array.")

            if crop.ndim != 3 or crop.shape[2] != 3:
                raise ValueError(f"Crop {index} must have 3 color channels.")

            if crop.shape[0] == 0 or crop.shape[1] == 0:
                raise ValueError(f"Crop {index} is empty.")

        feature_batches = []

        for start in range(0, len(crops), self.batch_size):
            batch = crops[start:start + self.batch_size]

            with torch.inference_mode():
                features = self.extractor(batch)

                if self.normalize:
                    features = F.normalize(features, p=2, dim=1)

            feature_batches.append(features.detach().cpu().numpy())

        return np.concatenate(feature_batches, axis=0)
