# Model files

This folder holds model adapters and future model files.

Recommended layout:

- `model_interface.py`: model registry and interface metadata.
- `checkpoints/`: shared local model files.
- `propainter/`: ProPainter official repository and checkpoints.
- `sd_inpaint/`: future SD/SDXL inpaint code/checkpoints.

Current implemented engines:

- `opencv_smart`: built-in smart fill.
- `lama`: LaMA/iopaint refine and refine pro when dependencies and model are installed.
- `propainter`: ProPainter video temporal inpainting when the official repo and weights are installed.

Reserved engines:

- `sd_inpaint`: diffusion image inpainting.
