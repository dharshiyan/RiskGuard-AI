
from src.common import Track, TrackStatus
from src.scene_engine.zone import Zone


class SceneEngine:
    """Evaluate person positions against camera-specific spatial zones."""

    def __init__(self):
        self.zones: dict[str, Zone] = {}

        # (camera_id, track_id) -> set of occupied zone IDs
        self.track_zone_memberships: dict[
            tuple[int, int], set[str]
        ] = {}

    def register_zone(self, zone: Zone) -> None:
        """Register a spatial zone."""

        if not isinstance(zone, Zone):
            raise TypeError("zone must be a Zone instance.")

        if zone.zone_id in self.zones:
            raise ValueError(
                f"Zone already registered: {zone.zone_id}"
            )

        self.zones[zone.zone_id] = zone

    def unregister_zone(self, zone_id: str) -> None:
        """Remove a zone and its existing membership references."""

        if zone_id not in self.zones:
            raise KeyError(f"Unknown zone: {zone_id}")

        del self.zones[zone_id]

        for memberships in self.track_zone_memberships.values():
            memberships.discard(zone_id)

    @staticmethod
    def _get_person_position(track: Track) -> tuple[float, float]:
        """Calculate the bottom-centre point of a person bounding box."""

        x = (track.bbox.x1 + track.bbox.x2) / 2.0
        y = track.bbox.y2

        return x, y

    def evaluate_track(self, track: Track) -> dict:
        """
        Evaluate one active person track against its camera's zones.

        Returns current zone memberships and entry/exit events.
        """

        if not isinstance(track, Track):
            raise TypeError("track must be a Track instance.")

        if track.status != TrackStatus.TRACKED:
            raise ValueError("Only active tracks can be evaluated.")

        if track.class_name.lower() != "person":
            raise ValueError("Only person tracks can be evaluated.")

        track_key = (track.camera_id, track.track_id)

        x, y = self._get_person_position(track)

        current_zones = {
            zone.zone_id
            for zone in self.zones.values()
            if (
                zone.camera_id == track.camera_id
                and zone.contains(x, y)
            )
        }

        previous_zones = self.track_zone_memberships.get(
            track_key,
            set(),
        )

        entered_zones = current_zones - previous_zones
        exited_zones = previous_zones - current_zones

        self.track_zone_memberships[track_key] = current_zones

        return {
            "camera_id": track.camera_id,
            "track_id": track.track_id,
            "position": (x, y),
            "current_zones": sorted(current_zones),
            "entered_zones": sorted(entered_zones),
            "exited_zones": sorted(exited_zones),
        }

    def process(self, tracks: list[Track]) -> list[dict]:
        """Evaluate multiple active person tracks."""

        if not isinstance(tracks, list):
            raise TypeError("tracks must be provided as a list.")

        results = []

        for track in tracks:
            if not isinstance(track, Track):
                raise TypeError("Every item must be a Track instance.")

            if (
                track.status == TrackStatus.TRACKED
                and track.class_name.lower() == "person"
            ):
                results.append(self.evaluate_track(track))

        return results

    def get_track_zones(
        self,
        camera_id: int,
        track_id: int,
    ) -> set[str]:
        """Return the current zone memberships of a track."""

        return self.track_zone_memberships.get(
            (camera_id, track_id),
            set(),
        ).copy()

    def get_camera_zones(self, camera_id: int) -> list[Zone]:
        """Return all zones registered for a camera."""

        return [
            zone
            for zone in self.zones.values()
            if zone.camera_id == camera_id
        ]

    def reset_track(self, camera_id: int, track_id: int) -> None:
        """Clear zone membership for one camera-specific track."""

        self.track_zone_memberships.pop(
            (camera_id, track_id),
            None,
        )

    def reset(self) -> None:
        """Clear all zones and membership state."""

        self.zones.clear()
        self.track_zone_memberships.clear()
