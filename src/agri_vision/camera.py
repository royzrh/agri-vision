"""Orbbec SDK adapter; no fake frames, no implicit calibration defaults."""
from contextlib import contextmanager
import cv2
import numpy as np
from .measurement import metric_depth


@contextmanager
def open_camera():
    try:
        from pyorbbecsdk import Pipeline, Config, AlignFilter, OBSensorType, OBStreamType
    except ImportError as exc:
        raise RuntimeError("Install the official Orbbec Python SDK v2 first") from exc
    pipeline = Pipeline()
    started = False
    try:
        config = Config()
        for sensor in (OBSensorType.COLOR_SENSOR, OBSensorType.DEPTH_SENSOR):
            profile = pipeline.get_stream_profile_list(sensor).get_default_video_stream_profile()
            config.enable_stream(profile)
        pipeline.start(config)
        started = True
        param = pipeline.get_camera_param()
        if param is None:
            raise RuntimeError("Camera calibration unavailable")
        intr = param.rgb_intrinsic
        yield pipeline, AlignFilter(align_to_stream=OBStreamType.COLOR_STREAM), intr
    finally:
        if started:
            pipeline.stop()


def color_image(frame):
    from pyorbbecsdk import OBFormat, FormatConvertFilter, OBConvertFormat
    w, h, fmt = frame.get_width(), frame.get_height(), frame.get_format()
    data = np.frombuffer(frame.get_data(), dtype=np.uint8)
    if fmt == OBFormat.MJPG:
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    if fmt == OBFormat.BGR:
        return data.reshape(h, w, 3).copy()
    if fmt == OBFormat.RGB:
        return cv2.cvtColor(data.reshape(h, w, 3), cv2.COLOR_RGB2BGR)
    conversions = {"YUYV": "YUYV_TO_RGB888", "UYVY": "UYVY_TO_RGB888",
                   "I420": "I420_TO_RGB888", "NV12": "NV12_TO_RGB888", "NV21": "NV21_TO_RGB888"}
    for name, conversion in conversions.items():
        if fmt == getattr(OBFormat, name, None):
            converter = FormatConvertFilter()
            converter.set_format_convert_format(getattr(OBConvertFormat, conversion))
            rgb = converter.process(frame)
            if rgb is None:
                raise RuntimeError("Color conversion failed")
            return cv2.cvtColor(np.frombuffer(rgb.get_data(), dtype=np.uint8).reshape(h,w,3), cv2.COLOR_RGB2BGR)
    raise RuntimeError(f"Unsupported color format: {fmt}")


def read_frame(pipeline, align, intr):
    from pyorbbecsdk import OBFormat
    frames = pipeline.wait_for_frames(1000)
    aligned = align.process(frames) if frames else None
    fs = aligned.as_frame_set() if aligned else None
    color = fs.get_color_frame() if fs else None
    depth = fs.get_depth_frame() if fs else None
    if color is None or depth is None:
        return None
    if depth.get_format() != OBFormat.Y16:
        raise RuntimeError("Expected Y16 depth frame")
    image = color_image(color)
    if image is None:
        return None
    raw = np.frombuffer(depth.get_data(), dtype=np.uint16).reshape(depth.get_height(),depth.get_width())
    z = metric_depth(raw, float(depth.get_depth_scale()))
    if image.shape[:2] != z.shape:
        raise RuntimeError("RGB and depth resolutions differ after alignment")
    h,w = z.shape
    iw,ih = getattr(intr,"width",w),getattr(intr,"height",h)
    if not iw or not ih:
        raise RuntimeError("Invalid calibration resolution")
    fx,fy = float(intr.fx)*w/iw,float(intr.fy)*h/ih
    return image,z,fx,fy


def depth_preview(depth, max_mm=5000):
    valid = np.isfinite(depth)
    gray = np.clip(np.where(valid,depth,0)/max_mm*255,0,255).astype(np.uint8)
    view = cv2.applyColorMap(gray,cv2.COLORMAP_JET)
    view[~valid] = 0
    return view
