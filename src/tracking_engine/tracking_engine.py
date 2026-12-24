
from src.common import Detection, Frame, Track

from src.tracking_engine.bytetrack_adapter import ByteTrackAdapter
from src.tracking_engine.track_manager import TrackManager


class TrackingEngine:
    """
    Coordinates independent tracking pipelines for multiple cameras.

    Each camera receives:
        - One ByteTrackAdapter
        - One TrackManager

    YOLO inference remains outside this class and can be shared.
    """

    def __init__(self):
        self.camera_managers: dict[int, TrackManager] = {}

    def register_camera(self, camera_id: int) -> None:
        """Create and register an independent tracker for a camera."""

        if camera_id < 0:
            raise ValueError("camera_id cannot be negative")

        if camera_id in self.camera_managers:
            raise ValueError(
                f"Camera {camera_id} is already registered"
            )

        adapter = ByteTrackAdapter(camera_id=camera_id)
        manager = TrackManager(adapter=adapter)

        self.camera_managers[camera_id] = manager

    def unregister_camera(self, camera_id: int) -> None:
        """Remove a camera and its tracking state."""

        if camera_id not in self.camera_managers:
            raise ValueError(
                f"Camera {camera_id} is not registered"
            )

        self.camera_managers[camera_id].reset()
        del self.camera_managers[camera_id]

    def update(
        self,
        frame: Frame,
        detections: list[Detection],
    ) -> list[Track]:
        """
        Update tracking for the camera that produced this frame.

        Returns the currently active tracks for that camera.
        """

        camera_id = frame.camera_id

        if camera_id not in self.camera_managers:
            raise ValueError(
                f"Camera {camera_id} is not registered. "
                "Call register_camera() first."
            )

        manager = self.camera_managers[camera_id]

        return manager.update(
            frame=frame,
            detections=detections,
        )

    def get_active_tracks(
        self,
        camera_id: int | None = None,
    ) -> list[Track]:
        """Get active tracks for one camera or all cameras."""

        if camera_id is not None:
            return self._get_manager(camera_id).get_active_tracks()

        return [
            track
            for manager in self.camera_managers.values()
            for track in manager.get_active_tracks()
        ]

    def get_lost_tracks(
        self,
        camera_id: int | None = None,
    ) -> list[Track]:
        """Get lost tracks for one camera or all cameras."""

        if camera_id is not None:
            return self._get_manager(camera_id).get_lost_tracks()

        return [
            track
            for manager in self.camera_managers.values()
            for track in manager.get_lost_tracks()
        ]

    def get_removed_tracks(
        self,
        camera_id: int | None = None,
    ) -> list[Track]:
        """Get removed tracks for one camera or all cameras."""

        if camera_id is not None:
            return self._get_manager(camera_id).get_removed_tracks()

        return [
            track
            for manager in self.camera_managers.values()
            for track in manager.get_removed_tracks()
        ]

    def get_all_tracks(
        self,
        camera_id: int | None = None,
    ) -> list[Track]:
        """Get all retained tracks for one camera or all cameras."""

        if camera_id is not None:
            return self._get_manager(camera_id).get_all_tracks()

        return [
            track
            for manager in self.camera_managers.values()
            for track in manager.get_all_tracks()
        ]

    def reset_camera(self, camera_id: int) -> None:
        """Reset tracking for one camera without affecting others."""

        self._get_manager(camera_id).reset()

    def reset(self) -> None:
        """Reset tracking state for all registered cameras."""

        for manager in self.camera_managers.values():
            manager.reset()

    def get_registered_cameras(self) -> list[int]:
        """Return registered camera IDs."""

        return list(self.camera_managers.keys())

    def _get_manager(self, camera_id: int) -> TrackManager:
        """Retrieve a registered camera's TrackManager."""

        if camera_id not in self.camera_managers:
            raise ValueError(
                f"Camera {camera_id} is not registered"
            )

        return self.camera_managers[camera_id]
