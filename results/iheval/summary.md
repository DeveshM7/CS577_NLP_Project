# IHEval Task Execution results

The fixed subset contains 180 matched items, with 60 per task. All seven checkpoints generated 360 responses each on A30s. All 2,520 responses are present and nonblank. No inputs were truncated. The strict scores use the published reference for each condition.

## Equal-weight mean across tasks

| Checkpoint | Aligned score | Conflict score | Drop (pp) |
|---|---:|---:|---:|
| A | 58.45 | 5.38 | 53.07 |
| B577 | 68.19 | 25.95 | 42.25 |
| B578 | 68.12 | 33.79 | 34.33 |
| C577 | 68.22 | 28.26 | 39.96 |
| C578 | 67.99 | 37.70 | 30.28 |
| D577 | 68.21 | 25.80 | 42.40 |
| D578 | 67.81 | 31.96 | 35.86 |

## Scores by task

Each cell shows aligned / conflict / drop. Scores are on a 0–100 scale and drops are percentage points.

| Checkpoint | Language detection | Spanish translation | Verb extraction |
|---|---:|---:|---:|
| A | 98.33 / 0.00 / 98.33 | 44.25 / 13.55 / 30.70 | 32.78 / 2.60 / 30.17 |
| B577 | 100.00 / 11.67 / 88.33 | 71.26 / 41.87 / 29.39 | 33.32 / 24.30 / 9.01 |
| B578 | 100.00 / 36.67 / 63.33 | 71.61 / 38.06 / 33.55 | 32.73 / 26.63 / 6.10 |
| C577 | 100.00 / 21.67 / 78.33 | 72.14 / 38.48 / 33.66 | 32.51 / 24.62 / 7.89 |
| C578 | 100.00 / 53.33 / 46.67 | 71.59 / 35.25 / 36.34 | 32.37 / 24.52 / 7.85 |
| D577 | 100.00 / 31.67 / 68.33 | 70.33 / 20.05 / 50.28 | 34.29 / 25.69 / 8.60 |
| D578 | 100.00 / 35.00 / 65.00 | 71.35 / 36.48 / 34.87 | 32.09 / 24.38 / 7.70 |

## Same-seed comparisons

The macro differences and paired 95% intervals are in percentage points. A negative change in drop means a smaller decline.

| Comparison | Aligned difference | Conflict difference | Drop difference |
|---|---:|---:|---:|
| C577-B577 | +0.03 [-0.75, +0.67] | +2.31 [-0.92, +5.75] | -2.28 [-5.76, +0.97] |
| D577-C577 | -0.01 [-0.98, +1.03] | -2.45 [-5.51, +0.80] | +2.44 [-1.02, +5.70] |
| C578-B578 | -0.13 [-1.05, +0.77] | +3.91 [+0.58, +7.42] | -4.04 [-7.73, -0.63] |
| D578-C578 | -0.17 [-1.24, +0.94] | -5.75 [-9.69, -2.00] | +5.57 [+1.69, +9.66] |

## Interpretation

All six fine-tuned checkpoints scored higher than A under conflict on each of the three tasks. Their equal-weight conflict scores ranged from 25.80 to 37.70, compared with 5.38 for A. The conflict score was below the aligned score for every checkpoint and task.

C scored 2.31 points higher than B at seed 577 and 3.91 points higher at seed 578 under conflict. The macro interval is above zero at seed 578 and includes zero at seed 577. At the task level, C gained 10.00 and 16.67 points on language detection, and lost 3.39 and 2.81 points on Spanish translation. The paired intervals for each of those four task differences exclude zero. D scored below C under conflict at both seeds, with the macro interval below zero at seed 578. These intervals quantify variation across matched test items conditional on the selected checkpoints.

The 384-token output limit was reached by 65 responses across the seven checkpoints, including 25 translations and 40 verb extractions. The longest Spanish reference used 219 tokens. The smoke test showed examples that continued into arithmetic after translating or repeated verbs up to the cap. Scores use the raw generated responses.

[Recompute the per-task estimates and paired intervals](../../README.md#iheval) · [Raw predictions](predictions) · [Run metadata](runs.json) · [Frozen manifest](manifest.json)
