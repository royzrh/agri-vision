"""Geometry in calibrated pixel coordinates; all depth values are millimetres."""
from dataclasses import dataclass, asdict
import math
import numpy as np


@dataclass(frozen=True)
class Measurement:
    distance_mm: float | None
    width_mm: float | None
    height_mm: float | None

    def to_dict(self):
        return asdict(self)


def metric_depth(raw, scale):
    """Convert camera depth units to mm; invalid measurements become NaN."""
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid camera depth scale")
    z = np.asarray(raw, dtype=np.float32) * scale
    z[(~np.isfinite(z)) | (z <= 20) | (z >= 10000)] = np.nan
    return z


def measure_box(depth_mm, bbox, fx, fy, mask=None):
    """Estimate projected dimensions, not true 3-D dimensions.

    Use an instance mask when present; otherwise use central 50% of box.
    """
    if depth_mm.ndim != 2:
        raise ValueError("Expected 2-D aligned depth image")
    if not all(math.isfinite(float(v)) for v in bbox):
        return Measurement(None, None, None)
    h, w = depth_mm.shape
    x1, y1, x2, y2 = map(int, bbox)
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return Measurement(None, None, None)
    if mask is not None:
        if mask.shape != depth_mm.shape:
            raise ValueError("Mask and depth must share pixel coordinates")
        roi = depth_mm[y1:y2, x1:x2]
        values = roi[np.asarray(mask[y1:y2, x1:x2], dtype=bool)]
    else:
        dx, dy = (x2-x1)//4, (y2-y1)//4
        values = depth_mm[y1+dy:y2-dy, x1+dx:x2-dx]
    valid = values[np.isfinite(values) & (values > 20) & (values < 10000)]
    if valid.size == 0:
        return Measurement(None, None, None)
    z = float(np.median(valid))
    def dim(pixels, focal):
        return round(pixels*z/focal, 1) if focal is not None and math.isfinite(focal) and focal > 0 else None
    return Measurement(round(z, 1), dim(x2-x1, fx), dim(y2-y1, fy))
