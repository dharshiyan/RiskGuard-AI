from src.common import Detection, Frame
from src.perception_engine.detectors.yolo_detector import YOLODetector
from src.tracking_reid_pipeline import TrackingReIDPipeline
from src.scene_engine.scene_engine import SceneEngine
from src.behavior_engine.behavior_engine import BehaviorEngine
from src.risk_engine.risk_engine import RiskEngine


class SurveillancePipeline:
    """
    Coordinates per-frame processing across the surveillance engines.

    Processing order:
        Detection -> Tracking/Re-ID -> Scene -> Behavior -> Risk
    """

    def __init__(
        self,
        detector=None,
        tracking_reid_pipeline=None,
        scene_engine=None,
        behavior_engine=None,
        risk_engine=None,
    ):
        self.detector = detector or YOLODetector()

        load_method = getattr(self.detector, "load", None)

        if callable(load_method):
            if not hasattr(self.detector, "model") or self.detector.model is None:
                load_method()

        self.tracking_reid_pipeline = (
            tracking_reid_pipeline or TrackingReIDPipeline()
        )
        self.scene_engine = scene_engine or SceneEngine()
        self.behavior_engine = behavior_engine or BehaviorEngine()
        self.risk_engine = risk_engine or RiskEngine()

    def register_camera(self, camera_id: int) -> None:
        """Register a camera with the tracking pipeline."""
        self.tracking_reid_pipeline.register_camera(camera_id)

    def unregister_camera(self, camera_id: int) -> None:
        """Unregister a camera from the tracking pipeline."""
        self.tracking_reid_pipeline.unregister_camera(camera_id)

    def process_frame(
        self,
        frame: Frame,
        detections: list[Detection] | None = None,
    ) -> dict:
        """
        Process one frame through the complete surveillance pipeline.

        If detections are not supplied, the configured detector performs
        inference on the frame.
        """
        if not isinstance(frame, Frame):
            raise TypeError("frame must be a Frame instance.")

        if detections is None:
            detections = self.detector.detect(frame)

        if not isinstance(detections, list):
            raise TypeError("detections must be a list of Detection objects.")

        if any(not isinstance(item, Detection) for item in detections):
            raise TypeError("Every item in detections must be a Detection.")

        tracking_result = self.tracking_reid_pipeline.process(
            frame=frame,
            detections=detections,
        )

        if not isinstance(tracking_result, dict):
            raise TypeError("Tracking pipeline must return a dictionary.")

        required_keys = {"tracks", "identity_assignments"}
        if not required_keys.issubset(tracking_result):
            raise ValueError(
                "Tracking pipeline result must contain "
                "'tracks' and 'identity_assignments'."
            )

        tracks = tracking_result["tracks"]
        identity_assignments = tracking_result["identity_assignments"]

        scene_results = self.scene_engine.process(tracks)
        behavior_results = self.behavior_engine.process(tracks)

        risk_results = self.risk_engine.process(
            behaviors=behavior_results,
            scene_results=scene_results,
            timestamp=frame.timestamp,
        )

        return {
            "camera_id": frame.camera_id,
            "frame_id": frame.frame_id,
            "detections": detections,
            "tracks": tracks,
            "identity_assignments": identity_assignments,
            "scene_results": scene_results,
            "behaviors": behavior_results,
            "risks": risk_results,
        }

    def reset(self) -> None:
        """Reset all pipeline engines and their stored state."""
        self.tracking_reid_pipeline.reset()
        self.scene_engine.reset()
        self.behavior_engine.reset()
        self.risk_engine.reset()