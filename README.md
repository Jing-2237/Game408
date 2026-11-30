<div align="center">
  <h1>Game408: Deep Reasoning from Clues to Actions in Long-Horizon Narrative Game Worlds</h1>
  <p>Jing Wang · Modi Jin · Shichao Chen</p>
  <p>
    <a href="https://arxiv.org/abs/2611.35460">Paper</a> ·
    <a href="https://jing-2237.github.io/Game408/">Project Page</a> ·
    <a href="https://huggingface.co/datasets/Jing2237/Game408-Data">Dataset</a> ·
    <a href="https://huggingface.co/Jing2237/GameHunter-v1">Model Weights</a>
  </p>
  <a href="https://jing-2237.github.io/Game408/">
    <img src="docs/assets/game408-cover.webp" width="880" alt="Game408 cover with a pixel-art character surrounded by game artwork">
  </a>
</div>

## Overview

Game408 is a benchmark for agents that play narrative games. It covers **54 games**, **408 checkpoints**, and **more than 24,000 human-annotated reasoning and action records**. At each checkpoint, the agent starts from a defined game state and works toward an objective. It can use the current screen and clues gathered earlier to decide what to do next.

**GameHunter** is the vision-language agent developed for Game408. It uses screenshots and interaction history to choose semantic actions such as clicking an object or dragging an item. This repository includes GameHunter training, offline evaluation against recorded actions, and live desktop evaluation with per-step scoring.

## Installation

```bash
git clone https://github.com/Jing-2237/Game408.git
cd Game408
python -m pip install -r requirements.txt
```

For verl training and Windows desktop setup, see the [installation guide](RUNBOOK.md#installation).

## Quick start

Run offline evaluation once the dataset and model weights are available. The [example configuration](configs/evaluation.example.json) accepts Hugging Face IDs or local paths.

```bash
python -m evaluation.run --config configs/evaluation.example.json
```

## Training and live evaluation

| Workflow | Example configuration |
| --- | --- |
| GRPO training | [grpo.example.json](configs/grpo.example.json) |
| On-policy distillation (OPD) | [opd.example.json](configs/opd.example.json) |
| Live desktop evaluation | [evaluation.live.example.json](configs/evaluation.live.example.json) |

See the [training and evaluation guide](RUNBOOK.md) for launch commands, checkpoints, and scoring setup.

## Repository layout

GameHunter uses PyTorch for model training and inference. The distributed training pipeline uses verl, and the workflow configurations are stored as JSON.

| Path | Contents |
| --- | --- |
| [`training/`](training/) | Student training, GRPO, OPD, and teacher selection |
| [`evaluation/`](evaluation/) | Offline and live evaluation, desktop control, and scoring |
| [`models/`](models/) | GameHunter model loading and generation |
| [`data/`](data/) | Dataset preparation and validation |
| [`configs/`](configs/) | Example training, evaluation, and tool configurations |

## Citation

```bibtex
@misc{wang2026game408,
  title         = {{Game408}: Deep Reasoning from Clues to Actions in Long-Horizon Narrative Game Worlds},
  author        = {Wang, Jing and Jin, Modi and Chen, Shichao},
  year          = {2026},
  eprint        = {2611.35460},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.35460}
}
```

## License

See the repository's [MIT License](LICENSE).
