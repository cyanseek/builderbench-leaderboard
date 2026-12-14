# A geometric controller for BuilderBench

[Watch the arch take shape](castle.mp4) · [See all 51 outcomes](RESULTS.md) · [Inspect the controller](planner.py) · [Replay the actions](verify.py)

The controller solved **50 of the 51 released puzzles** in a single frozen run, including both 50-block castles. It is a hand-designed, task-aware baseline for the public layouts. It reads the text after each action and never calls a language model. These results measure what a specialized controller can build in this simulator. Generalization to unseen layouts is untested.

![Front view of the completed 50-block arch with the gripper clear](arch.png)

| Puzzle | Actions / budget | Blocks in place | Arm home | Runner success |
| --- | ---: | ---: | --- | --- |
| [Castle with archdoor](records/cube-50-task-2.csv.gz) | 15,158 / 20,000 | 50/50 | Yes | Yes |
| [Castle](records/cube-50-task-1.csv.gz) | 16,388 / 20,000 | 50/50 | Yes | Yes |
| [15-block bridge](records/cube-15-task-2.csv.gz) | 5,998 / 6,000 | 15/15 | No | No |

## How the arch stays up

The overhang is precarious while its counterweight is missing. The planner orders placements by support height, builds from both sides, and uses small lateral offsets within the 5 mm tolerance to shift the contact areas. Interleaving the two walls leaves a clear vertical path for the gripper. When a block is buried, the controller moves its neighbor to a free staging site first. It checks the rounded positions and angles in the next observation before proceeding.

The [video](castle.mp4) and still show a development replay with the same action sequence as the frozen arch run. The video samples one frame every 25 control steps and plays at 25 fps, with short holds at the ends. You can render the scored CSV directly with the command below.

## Evaluation

- [BuilderBench revision de9130b](https://github.com/RajGhugare19/builderbench/tree/de9130b983236fc4b97ea8121801d09417e410dc), default physics, task budgets and success checks. The [adapter](entry.py) registers a local agent through two in-process hooks for agent creation and configuration. It uses the upstream runner and logger. Only the public text observation reaches the planner. It emits one validated five-component low-level action at a time.
- The public puzzles were used in development. There were **101 development starts** across the suite, including partial attempts, with 1–8 starts per puzzle and a cap of 100 per puzzle including evaluation. The [development ledger](records/development.json) separates these from the scored run. No best-of selection was applied to the frozen run.
- One fresh process and one scored episode per puzzle at seed 0, **103,973** control steps total. All 371 assigned block targets were met in the final states. The [runner](https://github.com/RajGhugare19/builderbench/blob/de9130b983236fc4b97ea8121801d09417e410dc/run.py#L183-L197) also checks the arm. On `cube-15-task-2` the hand still supported the block at (0.45, 0, 0.18) m when the episode timed out. The other 14 targets lie at x = 0.55 m in the [task definition](https://github.com/RajGhugare19/builderbench/blob/de9130b983236fc4b97ea8121801d09417e410dc/builderbench/create_task_data.py#L670-L688). The failure is included.
- The [records](records/results.json) include SHA-256 digests of the uncompressed upstream CSVs and the action streams. The [independent replay](records/replay.json) feeds those actions to fresh environments without importing the planner. It checks each text observation, block and arm flag, action validity, completion, step count and total return. It uses simulator state only for verification. All 50 successes terminated normally with the final 25 samples meeting the required conditions.

## Reproduce on Linux

Start in this `replay/` directory with Git, uv and a working EGL runtime. The reference machine used Ubuntu 24.04 on x86-64, CPython 3.12.3, NumPy 2.2.6 and MuJoCo 3.8.1. Exact contact dynamics can depend on the platform. No API keys are needed.

```sh
sha256sum -c MANIFEST.sha256
git clone https://github.com/RajGhugare19/builderbench.git upstream
git -C upstream checkout --detach de9130b983236fc4b97ea8121801d09417e410dc
uv venv --python 3.12.3
. .venv/bin/activate
uv pip install -r runtime.txt
export PYTHONPATH="$PWD/upstream" MUJOCO_GL=egl PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p upstream/builderbench/tasks
python upstream/builderbench/create_task_data.py
sha256sum -c TASKS.sha256
```

Replay one CSV or all of them. Rendering a video also requires FFmpeg with libx264.

```sh
python verify.py --task cube-50-task-2
python verify.py --task cube-50-task-2 --video my-arch.mp4
python verify.py --out my-replay.json
```

Run the frozen controller from scratch in an empty output directory and generate a leaderboard file for one puzzle.

```sh
sha256sum -c SHA256SUMS
python suite.py tasks.json --output results
python upstream/submit.py --results_dir results --level_id cube-50-task-2 \
  --agent_name geometric-planner --model_id cyanseek-blocks
```

The evaluator's `mean_num_episodes` is 1 per puzzle. The separately reported trial budget includes development. See the [upstream submission instructions](https://github.com/RajGhugare19/builderbench-leaderboard/tree/4e24355b3ea0c249f6359acb10237f52c2eea8ed) for how the board handles each task.
