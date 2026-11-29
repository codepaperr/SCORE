"""Tables of the author response, from the per-step log of the main setting.

    python rebuttal/summarize_main_setting.py

Reads rebuttal/main_setting_log/score_dynamics.jsonl (written by RayPPOTrainer._score_reweight)
and rebuttal/main_setting_log/timing.csv (per-step timing printed by the trainer).
Run: Qwen3-1.7B, thinking mode, 131 LiveCodeBench-v6 problems, seed 10, first 60 steps.
"""
import csv
import json
import os
import statistics as st

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "main_setting_log")
R = [json.loads(line) for line in open(os.path.join(HERE, "score_dynamics.jsonl"))]


def block(lo, hi):
    S = [r for r in R if lo <= r["step"] <= hi]
    a, b, c, d = (sum(r["quad"][q] for r in S) for q in "ABCD")
    groups = [g for r in S for g in r["groups"] if g[1] + g[3] > 0]
    return {
        "blind": 100 * b / (b + d),
        "bacc": 50 * (a / max(1, a + c) + d / max(1, b + d)),
        "rate": st.mean(list(r["blind_rate_before"].values())[0] for r in S),
        "blind_per_step": b / len(S),
        "fail_per_step": (b + d) / len(S),
        "mixed": 100 * sum(g[1] > 0 and g[3] > 0 for g in groups) / len(groups),
    }


print("Self-prediction on the training batches")
print("steps    blind spots among failures   balanced accuracy")
for lo, hi in [(1, 10), (11, 20), (21, 40), (41, 60)]:
    x = block(lo, hi)
    print(f"{lo:2d}-{hi:<3d}   {x['blind']:6.1f}%                      {x['bacc']:5.1f}%")

print("\nRunning blind-spot rate and blind spots")
print("steps    running rate   multiplier   blind spots/step   failures/step")
for lo, hi in [(1, 5), (6, 10), (11, 20), (21, 40), (41, 60)]:
    x = block(lo, hi)
    print(f"{lo:2d}-{hi:<3d}   {x['rate']:.3f}          {1 + x['rate']:.2f}         {x['blind_per_step']:5.0f}              {x['fail_per_step']:5.0f}")

x = block(1, 60)
print(f"\nProblems with failures that hold both a blind spot and a known failure in the same step: {x['mixed']:.1f}%")

tp = [sum(r["trunc_pass"][i] for r in R) for i in (0, 1)]
tf = [sum(r["trunc_fail"][i] for r in R) for i in (0, 1)]
print("\nSelf-evaluation prompts truncated at 512 tokens")
print(f"programs that pass {100 * tp[0] / tp[1]:.1f}%   programs that fail {100 * tf[0] / tf[1]:.1f}%   "
      f"all {100 * (tp[0] + tf[0]) / (tp[1] + tf[1]):.1f}%")

T = list(csv.DictReader(open(os.path.join(HERE, "timing.csv"))))
step = st.mean(float(r["step_s"]) for r in T)
sp = st.mean(float(r["selfpred_s"]) for r in T)
nh = st.mean(float(r["selfpred_not_hidden_s"]) for r in T)
print("\nTime per training step (one H200 GPU, 16 CPU cores)")
print(f"whole step {step:.0f} s   self-evaluation pass {sp:.1f} s ({100 * sp / step:.2f}%)   "
      f"not hidden by the sandbox {nh:.2f} s ({100 * nh / step:.2f}%)")
