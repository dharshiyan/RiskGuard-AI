
from datetime import datetime

from src.common import BoundingBox, Track, TrackStatus
from src.scene_engine import Zone, SceneEngine


def create_track(
    camera_id=0,
    track_id=1,
    x1=40,
    y1=40,
    x2=100,
    y2=150,
):
    timestamp = datetime(2026, 12, 23, 10, 0, 0)

    return Track(
        track_id=track_id,
        camera_id=camera_id,
        bbox=BoundingBox(x1, y1, x2, y2),
        confidence=0.95,
        class_id=0,
        class_name="person",
        frame_id=1,
        first_seen=timestamp,
        last_seen=timestamp,
        hits=1,
        missed_frames=0,
        status=TrackStatus.TRACKED,
    )


def run_tests():
    print("Testing SceneEngine...")

    engine = SceneEngine()

    restricted_zone = Zone(
        zone_id="restricted_01",
        camera_id=0,
        name="Restricted Area",
        zone_type="restricted",
        polygon=(
            (100, 100),
            (300, 100),
            (300, 300),
            (100, 300),
        ),
    )

    entrance_zone = Zone(
        zone_id="entrance_01",
        camera_id=0,
        name="Main Entrance",
        zone_type="entrance",
        polygon=(
            (350, 100),
            (500, 100),
            (500, 300),
            (350, 300),
        ),
    )

    engine.register_zone(restricted_zone)
    engine.register_zone(entrance_zone)

    # Test 1: Zone registration.
    assert len(engine.get_camera_zones(0)) == 2

    print("Test 1: Zone registration passed")

    # Test 2: Detect a person inside the restricted zone.
    track = create_track(
        x1=140,
        y1=120,
        x2=180,
        y2=200,
    )

    result = engine.evaluate_track(track)

    assert result["current_zones"] == ["restricted_01"]
    assert result["entered_zones"] == ["restricted_01"]
    assert result["exited_zones"] == []

    print("Test 2: Restricted-zone detection passed")

    # Test 3: Person remains inside; no repeated entry event.
    track.frame_id = 2

    result = engine.evaluate_track(track)

    assert result["current_zones"] == ["restricted_01"]
    assert result["entered_zones"] == []
    assert result["exited_zones"] == []

    print("Test 3: Continuous zone occupancy passed")

    # Test 4: Person exits the restricted zone.
    track.bbox = BoundingBox(400, 120, 450, 200)
    track.frame_id = 3

    result = engine.evaluate_track(track)

    assert result["current_zones"] == ["entrance_01"]
    assert result["entered_zones"] == ["entrance_01"]
    assert result["exited_zones"] == ["restricted_01"]

    print("Test 4: Zone exit and new zone entry passed")

    # Test 5: Person outside all zones.
    track.bbox = BoundingBox(550, 350, 600, 450)
    track.frame_id = 4

    result = engine.evaluate_track(track)

    assert result["current_zones"] == []
    assert result["entered_zones"] == []
    assert result["exited_zones"] == ["entrance_01"]

    print("Test 5: Outside-zone detection passed")

    # Test 6: Boundary point is considered inside.
    boundary_track = create_track(
        track_id=2,
        x1=80,
        y1=50,
        x2=120,
        y2=100,
    )

    result = engine.evaluate_track(boundary_track)

    assert "restricted_01" in result["current_zones"]

    print("Test 6: Polygon boundary handling passed")

    # Test 7: Camera-specific zones.
    other_camera_track = create_track(
        camera_id=1,
        track_id=1,
        x1=140,
        y1=120,
        x2=180,
        y2=200,
    )

    result = engine.evaluate_track(other_camera_track)

    assert result["current_zones"] == []

    print("Test 7: Camera-specific zone isolation passed")

    # Test 8: Process multiple tracks.
    track_a = create_track(track_id=3)
    track_b = create_track(
        track_id=4,
        x1=400,
        y1=120,
        x2=450,
        y2=200,
    )

    results = engine.process([track_a, track_b])

    assert len(results) == 2

    print("Test 8: Multiple-track processing passed")

    # Test 9: Reject non-person tracks.
    car_track = create_track(track_id=5)
    car_track.class_name = "car"

    try:
        engine.evaluate_track(car_track)
        raise AssertionError("Expected ValueError for non-person track.")
    except ValueError:
        pass

    print("Test 9: Non-person validation passed")

    # Test 10: Reject inactive tracks.
    inactive_track = create_track(track_id=6)
    inactive_track.status = TrackStatus.LOST

    try:
        engine.evaluate_track(inactive_track)
        raise AssertionError("Expected ValueError for inactive track.")
    except ValueError:
        pass

    print("Test 10: Inactive-track validation passed")

    # Test 11: Unregister a zone.
    engine.unregister_zone("entrance_01")

    assert all(
        zone.zone_id != "entrance_01"
        for zone in engine.get_camera_zones(0)
    )

    print("Test 11: Zone removal passed")

    # Test 12: Reset scene state.
    engine.reset()

    assert engine.get_camera_zones(0) == []
    assert engine.get_track_zones(0, 1) == set()

    print("Test 12: Scene reset passed")

    print("\nAll SceneEngine tests passed!")


if __name__ == "__main__":
    run_tests()
