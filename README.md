# AgriVision

A lightweight RGB-D crop inspection tool for the Orbbec Gemini 2 depth camera and Ultralytics YOLO. It captures real camera data, detects objects, and estimates their distance and projected dimensions. No web dashboard or simulated agricultural data is included.

## Features

- RGB and depth capture, spatial alignment, and metric depth conversion.
- YOLO object detection and instance segmentation with CPU or CUDA inference.
- Robust median depth estimation using an instance mask or the central region of a bounding box.
- Approximate projected width and height using calibrated camera intrinsics.
- OpenCV live preview, headless operation, and JSONL export.

## Installation

Use Python 3.10–3.12 in a virtual environment. Install a compatible [Orbbec Python SDK v2](https://github.com/orbbec/pyorbbecsdk) separately. For GPU inference, install a CUDA-compatible version of PyTorch.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -e .
```

Supply your own trusted YOLO model weights. No weights are distributed in this repository.

## Usage

```bash
agri-vision --model models/st.pt --device auto
agri-vision --model models/st.pt --headless --output outputs/detections.jsonl
agri-vision --help
```

Connect the camera before running. Press Q or Esc to close the preview, or Ctrl+C to stop headless operation.

## Measurement

Depth values are converted to millimetres using the camera's depth scale. The median of valid depth samples is used to estimate axial distance Z. Projected dimensions are estimated as W = Z * pixel_width / fx and H = Z * pixel_height / fy.

These are approximate projected dimensions, not full 3D measurements. Invalid measurements are exported as null. An empty detection list does not imply that a plant is disease-free.

## Tests

```bash
python -m unittest discover -s tests -v
```

Six unit tests cover depth conversion, geometry, invalid samples, masks, and bounding-box boundaries. Hardware accuracy and compatibility require validation on the target camera.

## License

Licensed under the [GNU Affero General Public License v3.0](LICENSE). See [THIRD_PARTY.md](THIRD_PARTY.md) for dependency information. Model weights and datasets are not included.
