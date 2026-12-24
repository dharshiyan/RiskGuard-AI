
import numpy as np

from src.common import BoundingBox, Frame, Track, TrackStatus
from src.reid_engine.crop_extractor import PersonCropExtractor


def create_frame():
    return Frame(
        frame_id=1,
        camera_id=0,
        image=np.zeros((640, 640, 3), dtype=np.uint8),
    )


def create_track(
    bbox=None,
    camera_id=0,
    frame_id=1,
    class_name="person",
):
    return Track(
        track_id=1,
        camera_id=camera_id,
        bbox=bbox or BoundingBox(100, 100, 200, 300),
        confidence=0.95,
        class_id=0,
        class_name=class_name,
        frame_id=frame_id,
    )


def main():
    print("\nTesting PersonCropExtractor...")

    extractor = PersonCropExtractor()
    frame = create_frame()

    # Test 1: Normal crop
    crop = extractor.extract(frame, create_track())

    assert crop.shape == (200, 100, 3)
    print("Test 1: Person crop extraction passed")

    # Test 2: Bounding box outside image boundaries
    track = create_track(
        bbox=BoundingBox(-20, -10, 100, 150)
    )
    crop = extractor.extract(frame, track)

    assert crop.shape == (150, 100, 3)
    print("Test 2: Boundary clipping passed")

    # Test 3: Camera mismatch
    try:
        extractor.extract(frame, create_track(camera_id=1))
        raise AssertionError("Camera mismatch was accepted")
    except ValueError:
        print("Test 3: Camera validation passed")

    # Test 4: Frame mismatch
    try:
        extractor.extract(frame, create_track(frame_id=2))
        raise AssertionError("Frame mismatch was accepted")
    except ValueError:
        print("Test 4: Frame validation passed")

    # Test 5: Non-person detection
    try:
        extractor.extract(
            frame,
            create_track(class_name="car"),
        )
        raise AssertionError("Non-person track was accepted")
    except ValueError:
        print("Test 5: Person class validation passed")

    # Test 6: Inactive track
    track = create_track()
    track.mark_missed()

    try:
        extractor.extract(frame, track)
        raise AssertionError("Inactive track was accepted")
    except ValueError:
        print("Test 6: Track status validation passed")

    # Test 7: Empty bounding box
    try:
        extractor.extract(
            frame,
            create_track(
                bbox=BoundingBox(100, 100, 100, 200)
            ),
        )
        raise AssertionError("Invalid bounding box was accepted")
    except ValueError:
        print("Test 7: Invalid bounding box validation passed")

    print("\nAll PersonCropExtractor tests passed!")


if __name__ == "__main__":
    main()
