# YOLOv5 Fire-Scene Detection: Recovered Baseline Only

This repository preserves a filtered generic YOLOv5 v7.0 source snapshot located during the project search. It does not claim a completed fire-scene detector.

## Repository contents

- `yolov5-v7-baseline-source.zip`: filtered generic YOLOv5 v7.0 source snapshot.
- `UPSTREAM_README.md`: upstream usage documentation.
- `requirements.txt`: baseline dependencies.
- `LICENSE`: retained upstream GPL-3.0 license.
- `.gitignore`: excludes local/generated files.
- This `README.md`: scope and missing project-specific materials.

## Not included / known gaps

- No fire/flame scene dataset or labels were found.
- No fire-specific class configuration or custom training configuration was found.
- No custom training logs, evaluation metrics, fire-scene predictions, or project report were found.
- No trained project checkpoint (`best.pt` / `last.pt`) was found.
- Generic pretrained weights, virtual environments, Git internals, caches, and unrelated image/data assets were excluded.
- The generic upstream examples are not results of a fire-scene project.

## Technical architecture

The source snapshot contains generic YOLOv5 training, inference, model, and utility code. Fire-specific adaptation and evaluation are absent.

## Tech stack

Python, PyTorch, and YOLOv5 v7.0.

## Installation and usage

See `UPSTREAM_README.md` and `requirements.txt` for the baseline setup. Fire-specific training and inference cannot be reproduced from this repository alone because the required data, configuration, and trained weights were not found.

## Provenance

This is a filtered copy of the generic source folder found locally. The original folder was not modified; the upstream license is included.
