# Reviewer gmkv

Unless a path is given, the files are in `../main_setting_log/`; `summary.txt` holds the tables, and
`python rebuttal/summarize_main_setting.py` regenerates them.

| Point | Number in the response | Where |
| --- | --- | --- |
| W1 | 19% of the failures are blind spots in the first five steps, about 3% after step 20 | `summary.txt`, second table (blind spots per step / failures per step) |
| W3 | Table A: blind spots among failures and balanced accuracy of the self-prediction over training | `summary.txt`, first table |
| W4 | Table B: time per training step, self-evaluation pass, and the part not hidden by the sandbox | `summary.txt`, last line; `timing.csv` |
| W1, C2 | larger training set: pass@1 of the base model, SDPO and SCORE on the unseen LCB-v6 problems | `../larger_training_set/summary.txt` |
