
from src.common import (
    BoundingBox,
    Detection,
    Frame,
    Track,
    TrackStatus,
)

from src.tracking_engine.bytetrack_adapter import ByteTrackAdapter


class TrackManager:
    """
    Manages application-level Track objects using ByteTrack results.

    One TrackManager must be created for each camera.
    """

    def __init__(self, adapter: ByteTrackAdapter):
        if adapter is None:
            raise ValueError("ByteTrackAdapter is required")

        self.adapter = adapter
        self.camera_id = adapter.camera_id

        # Stores active, lost and removed tracks.
        # Key: camera-local track ID.
        self.tracks: dict[int, Track] = {}

    def update(
        self,
        frame: Frame,
        detections: list[Detection],
    ) -> list[Track]:
        """
        Process a frame and synchronize application tracks
        with ByteTrack's tracking state.

        Returns currently active Track objects.
        """

        if frame.camera_id != self.camera_id:
            raise ValueError(
                f"Frame belongs to camera {frame.camera_id}, "
                f"but this manager belongs to camera {self.camera_id}"
            )

        # Run the camera-specific ByteTrack instance.
        tracking_results = self.adapter.update(frame, detections)

        # Process currently activated tracks.
        for result in tracking_results:

            track_id = int(result[4])
            detection_index = int(result[7])

            if not 0 <= detection_index < len(detections):
                raise RuntimeError(
                    f"Invalid detection index returned by ByteTrack: "
                    f"{detection_index}"
                )

            detection = detections[detection_index]

            if track_id not in self.tracks:

                self.tracks[track_id] = Track(
                    track_id=track_id,
                    camera_id=self.camera_id,
                    bbox=detection.bbox,
                    confidence=detection.confidence,
                    class_id=detection.class_id,
                    class_name=detection.class_name,
                    frame_id=frame.frame_id,
                    first_seen=frame.timestamp,
                    last_seen=frame.timestamp,
                )

            else:
                self.tracks[track_id].update_from_detection(
                    detection=detection,
                    frame_id=frame.frame_id,
                    timestamp=frame.timestamp,
                )

        # Synchronize tracks that ByteTrack currently considers lost.
        for byte_track in self.adapter.tracker.lost_stracks:

            track_id = int(byte_track.track_id)

            if track_id in self.tracks:
                self.tracks[track_id].mark_missed()

        # Synchronize tracks permanently removed by ByteTrack.
        for byte_track in self.adapter.tracker.removed_stracks:

            track_id = int(byte_track.track_id)

            if track_id in self.tracks:
                self.tracks[track_id].mark_removed()

        return self.get_active_tracks()

    def get_active_tracks(self) -> list[Track]:
        """Return tracks currently being tracked."""

        return [
            track
            for track in self.tracks.values()
            if track.status == TrackStatus.TRACKED
        ]

    def get_lost_tracks(self) -> list[Track]:
        """Return temporarily lost tracks."""

        return [
            track
            for track in self.tracks.values()
            if track.status == TrackStatus.LOST
        ]

    def get_removed_tracks(self) -> list[Track]:
        """Return permanently removed tracks."""

        return [
            track
            for track in self.tracks.values()
            if track.status == TrackStatus.REMOVED
        ]

    def get_all_tracks(self) -> list[Track]:
        """Return all tracks maintained by this manager."""

        return list(self.tracks.values())

    def reset(self) -> None:
        """Reset all tracking information for this camera."""

        self.adapter.reset()
        self.tracks.clear()
