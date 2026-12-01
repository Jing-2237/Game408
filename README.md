<div align="center">

<h1>Game408: Deep Reasoning from Clues to Actions in Long-Horizon Narrative Game Worlds</h1>

[**Jing Wang**](https://openreview.net/profile?id=~Jing_Wang145)<sup>1,&#42;</sup> · [**Modi Jin**](https://openreview.net/profile?id=~Modi_Jin1)<sup>1,&#42;</sup> · [**Shichao Chen**](https://openreview.net/profile?id=~Shichao_Chen3)<sup>2</sup>

<sup>1</sup> Nankai University · <sup>2</sup> Institute of Automation, Chinese Academy of Sciences

<sup>&#42;</sup> Equal contribution

**English** | [简体中文](README.zh-CN.md)

<a href="https://arxiv.org/abs/2611.35460"><img src="assets/readme/paper.svg" alt="Paper: 2611.35460"></a>
<a href="https://jing-2237.github.io/Game408/"><img src="assets/readme/project-page.svg" alt="Project: Page"></a>
<a href="https://huggingface.co/datasets/Jing2237/Game408-Data"><img src="assets/readme/dataset.svg" alt="Dataset: Game408"></a>
<a href="https://huggingface.co/Jing2237/GameHunter-v1"><img src="assets/readme/model.svg" alt="Model: GameHunter"></a>

<a href="https://jing-2237.github.io/Game408/"><img src="docs/assets/game408-cover.webp" alt="Game408 cover with a pixel-art character surrounded by game artwork" width="100%"></a>

</div>

## Overview

Game408 is a benchmark for agents that play narrative games. It covers **54 games**, **408 checkpoints**, and **more than 24,000 human-annotated reasoning and action records**. At each checkpoint, the agent starts from a defined game state and works toward an objective. It can use the current screen and clues gathered earlier to decide what to do next.

**GameHunter** is the vision-language agent developed for Game408. It uses screenshots and interaction history to choose semantic actions such as clicking an object or dragging an item. This repository includes GameHunter training, offline evaluation against recorded actions, and live desktop evaluation with per-step scoring.

For example, GameHunter can identify an object by description and emit a tool call like this.

```json
{
  "name": "mouse_click",
  "arguments": {"target": "the open book on the desk"}
}
```

## Installation

```bash
git clone https://github.com/Jing-2237/Game408.git
cd Game408
python -m pip install -r requirements.txt
```

For verl training and Windows desktop setup, see the [installation guide](RUNBOOK.md#installation).

## Quick start

### Summarize a saved run

Run the bundled example without downloading a model. The report includes objective completion, action efficiency, and latency.

```bash
python -m evaluation.run configs/scoring.example.json
```

### Run offline evaluation

Once the dataset and model weights are available, evaluate a small sample first. The [example configuration](configs/evaluation.example.json) accepts Hugging Face IDs or local paths.

```bash
python -m evaluation.run --config configs/evaluation.example.json --limit 10
```

## Training and live evaluation

[![GameHunter training pipeline from supervised fine-tuning through GRPO and on-policy distillation](docs/assets/gamehunter-pipeline.webp)](docs/assets/gamehunter-pipeline.webp)

*GameHunter training pipeline, Figure 2 in the paper.*

| Workflow | Example configuration |
| --- | --- |
| GRPO training | [grpo.example.json](configs/grpo.example.json) |
| On-policy distillation (OPD) | [opd.example.json](configs/opd.example.json) |
| Live desktop evaluation | [evaluation.live.example.json](configs/evaluation.live.example.json) |

See the [training and evaluation guide](RUNBOOK.md) for launch commands, checkpoints, and scoring setup.

## Evaluation protocol

Live evaluation scores each model decision using the screen and interaction history available before the action. The judge rates applicable criteria from 0 to 5.

- **Action** covers action selection and target grounding.
- **Reasoning** covers logical validity, trajectory consistency, clue use, memory recall, and action judgment.

The evaluator records each step in `steps.jsonl` and writes aggregate results, including mean step quality, to `metrics.json`.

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

### [Creative Commons Attribution-NonCommercial 4.0 International](https://creativecommons.org/licenses/by-nc/4.0/)

[Full license text](LICENSE) · [Figure and artwork credits](docs/assets/NOTICE.md)
