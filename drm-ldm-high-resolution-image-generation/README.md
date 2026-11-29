# DRM-LDM High-Resolution Image Generation

A research prototype and its associated undergraduate thesis describing latent-diffusion methods for high-resolution image generation and enhancement.

## Repository contents

- `DRM-LDM.py`: research prototype source script.
- `research-report-redacted.docx`: privacy-sanitized copy of the associated thesis.
- `requirements.txt`: direct Python dependencies inferred from imports.
- `.gitignore`: excludes local/generated files.
- This `README.md`: project scope and limitations.

## Not included / known gaps

- The original datasets and data-preparation assets are not included.
- Pretrained model checkpoints/weights are not included.
- The separate upstream latent-diffusion source tree is not included.
- Dependency versions and the original complete runtime environment were not recorded.
- The thesis describes experiments and metrics, but they have not been independently rerun from this repository.
- The script may need additional data and model access to run end to end.

## Technical architecture

The script uses PyTorch and Diffusers components, including a VAE, conditional U-Net, schedulers, and CLIP text components. The thesis describes text-guided generation and image-enhancement experiments.

## Tech stack

Python, PyTorch, Torchvision, Hugging Face Diffusers and Transformers, Accelerate, NumPy, Requests, Pillow, and tqdm.

## Installation and usage

Install dependencies from `requirements.txt` in a clean environment with a PyTorch build compatible with the target hardware. Exact reproduction requires recovering the missing data, model checkpoints, and environment details.

## Results and privacy

Treat values in the thesis as reported thesis results, not newly reproduced results. Identifying student fields and document creator metadata were removed from the uploaded thesis copy. Original local files remain unchanged.
