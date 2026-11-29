# CIFAR-10 Compact ResNet with Knowledge Distillation

A three-person NYU Tandon team project studying CIFAR-10 image classification under a five-million-parameter student-model budget.

## Project overview

The project trains compact pre-activation ResNet students and larger WRN-28-10 teachers from scratch, then studies augmentation, EMA, CutMix, and knowledge distillation. The team report states the final student has 4,696,394 trainable parameters and scored 0.881 on the private Kaggle leaderboard (12th of 81 teams) and 0.918 on the public leaderboard. These are team-reported results and have not been independently rerun in this repository copy.

This is a team project. The report names Minghao Wang, Ningning Han, and Xinyue Chen; it does not justify presenting the whole project as an individual-only implementation.

## Repository contents

- `cifar10-resnet-project-report.pdf`: copy of the shared team report.
- 13 training and evaluation notebooks (`step1_baseline.ipynb` through `step13_kd_long_full.ipynb`, including the optional Step 3b control and HPC-output notebook).
- `py_scripts/`: Python training, model, data preparation, prediction, and parameter-counting scripts, plus YAML configurations and dependencies.
- Root `requirements.txt` and `.gitignore`.
- This `README.md`.

## Not included

- CIFAR-10 image datasets.
- Model checkpoints and pretrained weights.
- Cached data, virtual environments, and per-run logs/submission outputs.
- Independent reproduction or validation of the reported metrics.

## Technical architecture

The report describes a pre-activation ResNet student with 4/4/3 residual blocks at widths 64, 128, and 256, global average pooling, and a 10-class output. WRN-28-10 teachers provide soft targets during training; inference uses the student. The experiments cover augmentation, EMA, CutMix, and teacher-student distillation.

## Tech stack

Python, PyTorch, Torchvision, Jupyter notebooks, CUDA, and NYU HPC / NVIDIA A100.

## Source and attribution

The notebooks and scripts in this private portfolio copy were copied from the shared source repository [MinghaoWang-NYU/cifar10-resnet-5m-distillation](https://github.com/MinghaoWang-NYU/cifar10-resnet-5m-distillation). That upstream repository remains unchanged. The source copy retains team/project context and does not claim sole authorship. No license file was present in the upstream repository at the time of copying; confirm the team's preferred license before redistributing the source more broadly.
