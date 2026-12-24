
import numpy as np

from src.infrastructure.config.config_manager import ConfigManager


class FeatureMatcher:
    """Compare OSNet appearance features using cosine similarity."""

    def __init__(self):
        config = ConfigManager().reid["reid"]["matching"]

        self.metric = config["metric"]
        self.similarity_threshold = float(
            config["similarity_threshold"]
        )

        if self.metric != "cosine":
            raise ValueError(
                f"Unsupported matching metric: {self.metric}"
            )

        if not -1.0 <= self.similarity_threshold <= 1.0:
            raise ValueError("Invalid similarity threshold.")

    @staticmethod
    def _validate_feature(feature: np.ndarray) -> np.ndarray:
        if not isinstance(feature, np.ndarray):
            raise TypeError("Feature must be a NumPy array.")

        if feature.ndim != 1:
            raise ValueError("Feature must be a one-dimensional vector.")

        if feature.size == 0:
            raise ValueError("Feature cannot be empty.")

        if not np.issubdtype(feature.dtype, np.number):
            raise TypeError("Feature must contain numeric values.")

        feature = feature.astype(np.float32, copy=False)

        if not np.isfinite(feature).all():
            raise ValueError("Feature contains invalid values.")

        if np.linalg.norm(feature) == 0:
            raise ValueError("Feature cannot be a zero vector.")

        return feature

    def similarity(
        self,
        feature_a: np.ndarray,
        feature_b: np.ndarray
    ) -> float:
        """Calculate cosine similarity between two feature vectors."""

        feature_a = self._validate_feature(feature_a)
        feature_b = self._validate_feature(feature_b)

        if feature_a.shape != feature_b.shape:
            raise ValueError("Feature dimensions must match.")

        norm_a = np.linalg.norm(feature_a)
        norm_b = np.linalg.norm(feature_b)

        score = np.dot(feature_a, feature_b) / (norm_a * norm_b)

        return float(np.clip(score, -1.0, 1.0))

    def is_match(
        self,
        feature_a: np.ndarray,
        feature_b: np.ndarray
    ) -> bool:
        """Determine whether two features meet the threshold."""

        score = self.similarity(feature_a, feature_b)

        return score >= self.similarity_threshold

    def find_best_match(
        self,
        query_feature: np.ndarray,
        gallery_features: dict[int, np.ndarray]
    ) -> tuple[int | None, float]:
        """Find the most similar identity feature in the gallery."""

        query_feature = self._validate_feature(query_feature)

        if not gallery_features:
            return None, 0.0

        best_identity_id = None
        best_score = -1.0

        for identity_id, gallery_feature in gallery_features.items():

            score = self.similarity(
                query_feature,
                gallery_feature
            )

            if score > best_score:
                best_score = score
                best_identity_id = identity_id

        if best_score < self.similarity_threshold:
            return None, best_score

        return best_identity_id, best_score
