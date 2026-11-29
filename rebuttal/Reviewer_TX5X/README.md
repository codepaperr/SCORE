# Reviewer TX5X

Unless a path is given, the files are in `../main_setting_log/`; `summary.txt` holds the tables, and
`python rebuttal/summarize_main_setting.py` regenerates them.

| Point | Number in the response | Where |
| --- | --- | --- |
| W1 | about 10% of the problems with failures hold both a blind spot and a known failure in the same step | `summary.txt`, from the `groups` field of `score_dynamics.jsonl` |
| W3 | Table A: blind spots among failures and balanced accuracy of the self-prediction over training | `summary.txt`, first table |
| C1 | self-evaluation pass = 0.48% of a training step on the second cluster | `summary.txt`, last line; `timing.csv` |
| C2 | Table B: share of self-evaluation prompts truncated at 512 tokens, for passing and failing programs | `summary.txt`; `trunc_pass` / `trunc_fail` in `score_dynamics.jsonl` |
| W1 | larger training set: pass@1 of the base model, SDPO and SCORE on the unseen LCB-v6 problems | `../larger_training_set/summary.txt` |
