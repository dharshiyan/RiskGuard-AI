
import numpy as np

from src.reid_engine.feature_extractor import OSNetFeatureExtractor


def main():
    print("Testing OSNetFeatureExtractor...")

    extractor = OSNetFeatureExtractor()

    crops = [
        np.random.randint(0, 256, (256, 128, 3), dtype=np.uint8)
        for _ in range(5)
    ]

    features = extractor.extract(crops)

    assert features.shape == (5, 512)
    assert np.isfinite(features).all()

    norms = np.linalg.norm(features, axis=1)

    if extractor.normalize:
        assert np.allclose(norms, 1.0, atol=1e-5)

    print("Feature shape:", features.shape)
    print("Feature norms:", norms)
    print("All features finite:", np.isfinite(features).all())

    print("\nAll OSNetFeatureExtractor tests passed!")


if __name__ == "__main__":
    main()
