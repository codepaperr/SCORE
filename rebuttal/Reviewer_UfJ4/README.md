# Reviewer UfJ4

Unless a path is given, the files are in `../main_setting_log/`; `summary.txt` holds the tables, and
`python rebuttal/summarize_main_setting.py` regenerates them.

| Point | Number in the response | Where |
| --- | --- | --- |
| W1 | self-evaluation pass = 0.48% of a training step on the second cluster | `summary.txt`, last line; `timing.csv` |
| W3 | Table A: running blind-spot rate, multiplier, blind spots and failures per step | `summary.txt`, second table; `blind_rate_before`, `n_blind`, `n_fail` in `score_dynamics.jsonl` |
| C2 | 76.5% of the self-evaluation prompts are truncated at 512 tokens (75.7% passing, 76.6% failing) | `summary.txt`; `trunc_pass` / `trunc_fail` in `score_dynamics.jsonl` |
| C3 | maximum generation length 8192 tokens (`data.max_response_length` in `verl/trainer/config/score.yaml`) | config file |
| W2 | larger training set: pass@1 of the base model, SDPO and SCORE on the unseen LCB-v6 problems | `../larger_training_set/summary.txt` |
