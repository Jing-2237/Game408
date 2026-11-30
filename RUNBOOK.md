# Game408 Training and Evaluation

## Installation

Training uses Linux, NVIDIA CUDA, and verl. The setup in Appendix A uses eight NVIDIA RTX PRO 6000 GPUs, FSDP, AdamW with a learning rate of `1e-5`, and LoRA with rank 64 and alpha 128. `requirements-verl.txt` pins the verl commit and Transformers version.

Install CUDA builds of PyTorch and torchvision that match your machine, then install the training dependencies.

```bash
python -m pip install -r requirements-verl.txt
```

You can also use verl's CUDA 13.0 dependency lockfile.

```bash
git clone https://github.com/verl-project/verl.git ../verl
git -C ../verl checkout e8737af4c65a7be7e090da0f7299914a2c928f4b
(cd ../verl && uv sync --extra fsdp --extra native-cu130torch213)
source ../verl/.venv/bin/activate
uv pip install -r requirements.txt
```

For evaluation, install `requirements.txt`. On the Windows machine running the desktop controller, install `requirements-desktop.txt`. To load GameHunter on that machine, also install `requirements.txt`.

## Data and models

Each JSONL record has `messages`, `images`, `tools`, `sample_id`, and `metadata`. The input supports `<image>`, standalone `tool_call` messages, and native `tool_calls`. The `metadata.game_id` and `metadata.stage_id` fields identify the game and stage. The training and evaluation configs use [Game408-Data](https://huggingface.co/datasets/Jing2237/Game408-Data) by default. The evaluation config uses [GameHunter-v1](https://huggingface.co/Jing2237/GameHunter-v1). The live manifests are `checkpoints/train.json` and `checkpoints/val.json`. Student SFT uses the 42 Game408 training games.

```bash
python -m data.prepare --data Jing2237/Game408-Data --split train --limit 2 --check-images
python -m training.train --config configs/training.example.json --validate-config
torchrun --standalone --nproc-per-node=8 -m training.train --config configs/training.example.json
```

## GRPO and OPD

In `teachers.json`, map each game and stage to a full teacher checkpoint, for example `{"game_a":{"stage_1":"./weights/game_a_stage_1"}}`. Configure the desktop environment described below before launching either stage.

```bash
GRPO_OUT=runs/grpo
python -m training.train --config configs/grpo.example.json --teachers teachers.json --check-inputs
torchrun --standalone --nproc-per-node=8 -m training.train --config configs/grpo.example.json --teachers teachers.json --output-dir "$GRPO_OUT"
python -m training.train --config configs/opd.example.json --teachers teachers.json --model "$GRPO_OUT/final" --check-inputs
torchrun --standalone --nproc-per-node=8 -m training.train --config configs/opd.example.json --teachers teachers.json --model "$GRPO_OUT/final"
```

GRPO starts from the student weights in its config. OPD loads the GRPO `final` checkpoint. For each decision, the stage teacher reads the context and provides token-level supervision. The student is sharded across eight GPUs. OPD switches among up to six cached full teacher models. The active teacher runs on `teacher_device` and the others are cached on CPU. See the JSON files above for training parameters.

## Evaluation

Live evaluation reuses the closed-source model and scoring callback from OPD. The judge scores each step using the pre-action screen, history, and the model's decision.

```bash
python -m evaluation.run --config configs/evaluation.example.json
torchrun --standalone --nproc-per-node=4 -m evaluation.run --config configs/evaluation.live.example.json
python -m evaluation.run configs/scoring.example.json
```

- Offline evaluation reads JSONL records with reference actions and reports tool-call metrics by game and reasoning horizon (D0–D3). It writes `predictions.json` and `metrics.json`.
- Live evaluation stops a checkpoint after 48 consecutive step quality scores below 0.32. When all seven criteria are scored, step quality is their sum divided by 35. If any criterion is unrated, the judge supplies `quality`. A score of 0.32 or above resets the count.
- In `metrics.json`, `mean_step_quality` is the arithmetic mean of the step quality scores on a 0–1 scale. `scored_steps` is the number of steps in that mean.
- `steps.jsonl` records the step number, seven raw scores (0–5), step quality, and `step_interval_seconds`. The interval runs from the start of the current action to the start of the next executed action. The desktop controller supplies the clock for bridged actions. Skipped calls and the final executed action have a null interval. `latency_seconds` records elapsed time from model input to action completion and is null for skipped calls.
- Live evaluation writes `traces.json`, `metrics.json`, and `frames/`. For a single foreground game on Windows, run `python -m evaluation.run --config configs/evaluation.desktop.example.json --game GAME_ID --checkpoint CHECKPOINT_ID`.

## Checkpoints and callbacks

Set `checkpoint_manifest` to a local or Hugging Face manifest. Each entry includes `id`, `game`, `stage`, `goal`, and `budget`. Training entries also include `round` and `group`. For save restoration, set `save` in the entry and configure `restore_command` for the game.

Open the game on Windows, navigate to its starting screen, and set `window_title`. To connect from Linux, set `environment.type` to `desktop_bridge` and configure `desktop_port`. Use a separate desktop session and port for each parallel game.

```powershell
python -m evaluation.desktop --listen 8776
```

```bash
ssh -N -L 8776:127.0.0.1:8776 WINDOWS_HOST
```

Grounding and objective checks are in `evaluation/desktop.py`, scoring and reference-action verification in `evaluation/judge.py`, memory summaries in `evaluation/memory.py`, and the closed-source player in `models/gamehunter.py`. Set the prompt and API call next to the corresponding callback. Use `evaluation.memory:summarizer` to enable summaries and `models.gamehunter:agent_factory` to use a closed-source model as the player.

Run `python -m unittest discover -s tests -v` to check the local workflows.
