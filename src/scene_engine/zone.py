
from dataclasses import dataclass


@dataclass(slots=True)
class Zone:
    """Represent a polygonal spatial zone belonging to one camera."""

    zone_id: str
    camera_id: int
    name: str
    zone_type: str
    polygon: tuple[tuple[int, int], ...]

    def __post_init__(self):
        if not isinstance(self.zone_id, str) or not self.zone_id.strip():
            raise ValueError("zone_id must be a non-empty string.")

        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string.")

        if not isinstance(self.zone_type, str) or not self.zone_type.strip():
            raise ValueError("zone_type must be a non-empty string.")

        if (
            not isinstance(self.camera_id, int)
            or isinstance(self.camera_id, bool)
            or self.camera_id < 0
        ):
            raise ValueError("camera_id must be a non-negative integer.")

        if not isinstance(self.polygon, (tuple, list)):
            raise TypeError("polygon must be a tuple or list of points.")

        if len(self.polygon) < 3:
            raise ValueError("A polygon must contain at least three points.")

        validated_points = []

        for point in self.polygon:
            if not isinstance(point, (tuple, list)) or len(point) != 2:
                raise ValueError("Each polygon point must contain x and y.")

            x, y = point

            if (
                not isinstance(x, int)
                or isinstance(x, bool)
                or not isinstance(y, int)
                or isinstance(y, bool)
            ):
                raise TypeError("Polygon coordinates must be integers.")

            if x < 0 or y < 0:
                raise ValueError("Polygon coordinates cannot be negative.")

            validated_points.append((x, y))

        if len(set(validated_points)) < 3:
            raise ValueError("Polygon must contain at least three distinct points.")

        self.polygon = tuple(validated_points)

    def contains(self, x: float, y: float) -> bool:
        """Return whether a point is inside or on the polygon boundary."""

        import cv2
        import numpy as np

        point = (float(x), float(y))

        polygon = np.asarray(self.polygon, dtype=np.int32)

        result = cv2.pointPolygonTest(
            polygon,
            point,
            False,
        )

        return result >= 0
