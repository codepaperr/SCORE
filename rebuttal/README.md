# Author-response add-ons

One folder per reviewer. Each reviewer folder maps the points of that review to the files that
back the numbers in our response.

## What was measured

We repeated the main setting of the paper (Qwen3-1.7B, thinking mode, the 131 LiveCodeBench-v6
problems, seed 10, hyperparameters of `verl/trainer/config/score.yaml`) on a second cluster
(one H200 GPU, 16 CPU cores) and logged every step.

| File | Content |
| --- | --- |
| `main_setting_log/score_dynamics.jsonl` | one line per step: running blind-spot rate, blind-spot and failure counts, the A/B/C/D composition of every problem's rollouts, weights and multipliers, truncation of the 512-token self-evaluation prompt |
| `main_setting_log/timing.csv` | per-step time of the whole step, the rollout, the sandbox, the self-evaluation pass, and the part of that pass that is not hidden by the sandbox |
| `main_setting_log/summary.txt` | the tables of the response, produced by `python rebuttal/summarize_main_setting.py` |

## Larger training set

SCORE and SDPO were also trained on 737 LiveCodeBench problems released before 2025-02, which share
no problem with the 131 LCB-v6 problems (`bash rebuttal/run.sh temporal score 10` and
`... temporal sdpo 10`). The checkpoints after 60 steps and the base model were evaluated on the 131
LCB-v6 problems with all tests, 8 samples per problem.

| File | Content |
| --- | --- |
| `larger_training_set/summary.txt` | pass@1 and pass@4 of the base model, SDPO and SCORE |
| `larger_training_set/{base,sdpo,score}_lcb.json` | the verdict of every sample |

The evaluation uses the two stages of `eval.py`, with `SANDBOX_MOD_DIR=rebuttal/sandbox_mod`:
`--stage gen --n 8` writes the samples (GPU), and `--stage score` runs the sandbox on them (CPU).

## What was added to the code

- Per-step logging in `RayPPOTrainer._score_reweight` (writes `score_dynamics.jsonl`).
- `weighting_control=kn` (method `score_kn` in `train.sh`): failures weighted by the group success
  rate k/N instead of the self-prediction. The code is in place; results over the full 120 steps
  and three seeds will be reported in the revision.
- `run.sh`, `eval.sh`: start and evaluate one add-on run. `analyze_dynamics.py`: further statistics
  of a `score_dynamics.jsonl`.
