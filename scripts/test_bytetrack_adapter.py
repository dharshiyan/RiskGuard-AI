
import numpy as np

from src.common import BoundingBox, Detection, Frame
from src.tracking_engine.bytetrack_adapter import ByteTrackAdapter


def create_frame(frame_id: int, camera_id: int = 0) -> Frame:
    return Frame(
        frame_id=frame_id,
        camera_id=camera_id,
        image=np.zeros((640, 640, 3), dtype=np.uint8),
    )


def create_detection(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    confidence: float = 0.90,
) -> Detection:
    return Detection(
        class_id=0,
        class_name="person",
        confidence=confidence,
        bbox=BoundingBox(
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
        ),
    )


def main():
    print("\nTesting ByteTrackAdapter...")

    tracker = ByteTrackAdapter(camera_id=0)

    # Frame 1: First person detection
    frame1 = create_frame(1)

    detections1 = [
        create_detection(100, 100, 200, 300)
    ]

    output1 = tracker.update(frame1, detections1)

    assert output1.shape[1] == 8
    assert len(output1) == 1

    first_track_id = int(output1[0, 4])

    print("Frame 1:", output1)
    print("Initial Track ID:", first_track_id)

    # Frame 2: Same person moves slightly
    frame2 = create_frame(2)

    detections2 = [
        create_detection(105, 105, 205, 305, 0.88)
    ]

    output2 = tracker.update(frame2, detections2)

    assert len(output2) == 1

    second_track_id = int(output2[0, 4])

    print("\nFrame 2:", output2)
    print("Updated Track ID:", second_track_id)

    assert first_track_id == second_track_id, (
        "ByteTrack failed to maintain the same track ID"
    )

    # Frame 3: No detections
    frame3 = create_frame(3)

    output3 = tracker.update(frame3, [])

    assert output3.shape == (0, 8)

    print("\nFrame 3: No detections")
    print("Output shape:", output3.shape)

    # Camera isolation validation
    try:
        wrong_frame = create_frame(4, camera_id=1)
        tracker.update(wrong_frame, [])
        raise AssertionError("Camera isolation validation failed")

    except ValueError:
        print("\nCamera isolation: Passed")

    print("\nAll ByteTrackAdapter tests passed!")


if __name__ == "__main__":
    main()
