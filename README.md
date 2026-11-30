# Game408

Game408 is a benchmark for agents in narrative games. This repository contains the GameHunter training and evaluation code.

[Paper](https://arxiv.org/abs/2611.35460) · [Project page](https://jing-2237.github.io/Game408/) · [Dataset](https://huggingface.co/datasets/Jing2237/Game408-Data) · [Model](https://huggingface.co/Jing2237/GameHunter-v1)

## Quick start

Run offline evaluation once the dataset and model are available.

```bash
python -m pip install -r requirements.txt
python -m evaluation.run --config configs/evaluation.example.json
```

See the [usage guide](RUNBOOK.md) for GRPO, OPD, and desktop evaluation.

[License](LICENSE)
