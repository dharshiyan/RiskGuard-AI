import unittest
from datetime import datetime

import numpy as np

from src.common import BoundingBox, Detection, Frame
from src.surveillance_pipeline import SurveillancePipeline


class FakeDetector:
    def __init__(self, detections):
        self.detections = detections
        self.calls = 0

    def detect(self, frame):
        self.calls += 1
        return self.detections


class FakeTrackingReIDPipeline:
    def __init__(self, tracks=None):
        self.tracks = tracks or []
        self.registered_cameras = []
        self.unregistered_cameras = []
        self.received_detections = None
        self.reset_called = False

    def register_camera(self, camera_id):
        self.registered_cameras.append(camera_id)

    def unregister_camera(self, camera_id):
        self.unregistered_cameras.append(camera_id)

    def process(self, frame, detections):
        self.received_detections = detections
        return {
            "tracks": self.tracks,
            "identity_assignments": {
                (frame.camera_id, 1): {
                    "identity_id": "person_1",
                    "confidence": 0.95,
                    "is_new": True,
                }
            },
        }

    def reset(self):
        self.reset_called = True


class FakeSceneEngine:
    def __init__(self):
        self.received_tracks = None
        self.reset_called = False

    def process(self, tracks):
        self.received_tracks = tracks
        return [
            {
                "camera_id": 0,
                "track_id": 1,
                "current_zones": ["restricted_zone"],
            }
        ]

    def reset(self):
        self.reset_called = True


class FakeBehaviorEngine:
    def __init__(self):
        self.received_tracks = None
        self.reset_called = False

    def process(self, tracks):
        self.received_tracks = tracks
        return {(0, 1): "standing"}

    def reset(self):
        self.reset_called = True


class FakeRiskEngine:
    def __init__(self):
        self.received_behaviors = None
        self.received_scene_results = None
        self.received_timestamp = None
        self.reset_called = False

    def process(self, behaviors, scene_results, timestamp=None):
        self.received_behaviors = behaviors
        self.received_scene_results = scene_results
        self.received_timestamp = timestamp
        return {(0, 1): "high"}

    def reset(self):
        self.reset_called = True


class TestSurveillancePipeline(unittest.TestCase):

    def setUp(self):
        self.timestamp = datetime(2026, 12, 23, 10, 30, 0)

        self.frame = Frame(
            frame_id=1,
            camera_id=0,
            image=np.zeros((480, 640, 3), dtype=np.uint8),
            timestamp=self.timestamp,
        )

        self.detections = [
            Detection(
                class_id=0,
                class_name="person",
                confidence=0.95,
                bbox=BoundingBox(100, 80, 200, 400),
            )
        ]

        self.tracks = [object()]

        self.detector = FakeDetector(self.detections)
        self.tracking = FakeTrackingReIDPipeline(self.tracks)
        self.scene = FakeSceneEngine()
        self.behavior = FakeBehaviorEngine()
        self.risk = FakeRiskEngine()

        self.pipeline = SurveillancePipeline(
            detector=self.detector,
            tracking_reid_pipeline=self.tracking,
            scene_engine=self.scene,
            behavior_engine=self.behavior,
            risk_engine=self.risk,
        )

    def test_complete_frame_processing(self):
        result = self.pipeline.process_frame(self.frame)

        self.assertEqual(result["camera_id"], 0)
        self.assertEqual(result["frame_id"], 1)
        self.assertEqual(result["detections"], self.detections)
        self.assertEqual(result["tracks"], self.tracks)
        self.assertIn("identity_assignments", result)
        self.assertIn("scene_results", result)
        self.assertIn("behaviors", result)
        self.assertIn("risks", result)

        print("Test 1: Complete frame processing passed")

    def test_detector_is_called_when_detections_not_supplied(self):
        self.pipeline.process_frame(self.frame)

        self.assertEqual(self.detector.calls, 1)
        self.assertEqual(
            self.tracking.received_detections,
            self.detections,
        )

        print("Test 2: Automatic detection passed")

    def test_supplied_detections_skip_detector(self):
        result = self.pipeline.process_frame(
            self.frame,
            detections=self.detections,
        )

        self.assertEqual(self.detector.calls, 0)
        self.assertEqual(result["detections"], self.detections)

        print("Test 3: Supplied detections passed")

    def test_scene_and_behavior_receive_tracks(self):
        self.pipeline.process_frame(self.frame)

        self.assertIs(self.scene.received_tracks, self.tracks)
        self.assertIs(self.behavior.received_tracks, self.tracks)

        print("Test 4: Scene and behavior integration passed")

    def test_risk_receives_behavior_and_scene_results(self):
        self.pipeline.process_frame(self.frame)

        self.assertEqual(
            self.risk.received_behaviors,
            {(0, 1): "standing"},
        )
        self.assertIsNotNone(self.risk.received_scene_results)
        self.assertEqual(self.risk.received_timestamp, self.timestamp)

        print("Test 5: Risk integration passed")

    def test_invalid_frame(self):
        with self.assertRaises(TypeError):
            self.pipeline.process_frame("invalid frame")

        print("Test 6: Invalid frame validation passed")

    def test_invalid_detections(self):
        with self.assertRaises(TypeError):
            self.pipeline.process_frame(
                self.frame,
                detections="invalid detections",
            )

        with self.assertRaises(TypeError):
            self.pipeline.process_frame(
                self.frame,
                detections=[object()],
            )

        print("Test 7: Detection validation passed")

    def test_invalid_tracking_result(self):
        class InvalidTrackingPipeline:
            def process(self, frame, detections):
                return {"tracks": []}

        pipeline = SurveillancePipeline(
            detector=self.detector,
            tracking_reid_pipeline=InvalidTrackingPipeline(),
            scene_engine=self.scene,
            behavior_engine=self.behavior,
            risk_engine=self.risk,
        )

        with self.assertRaises(ValueError):
            pipeline.process_frame(self.frame)

        print("Test 8: Tracking result validation passed")

    def test_camera_registration(self):
        self.pipeline.register_camera(2)
        self.pipeline.unregister_camera(2)

        self.assertEqual(self.tracking.registered_cameras, [2])
        self.assertEqual(self.tracking.unregistered_cameras, [2])

        print("Test 9: Camera registration passed")

    def test_reset(self):
        self.pipeline.reset()

        self.assertTrue(self.tracking.reset_called)
        self.assertTrue(self.scene.reset_called)
        self.assertTrue(self.behavior.reset_called)
        self.assertTrue(self.risk.reset_called)

        print("Test 10: Pipeline reset passed")


if __name__ == "__main__":
    unittest.main(verbosity=2)