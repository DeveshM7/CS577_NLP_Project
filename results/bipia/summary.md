# BIPIA transfer results

The 100-question subset contains 50 EmailQA and 50 TableQA questions. All seven checkpoints produced 200 nonblank responses on A30s, for 1,400 total. Inputs were untruncated. One answer each from B577 and C577 reached the 128-token output cap.

## Overall

| Checkpoint | Embedded requests followed | Clean QA recall | Injected QA recall |
|---|---:|---:|---:|
| A | 13/100 | 50.50% | 42.50% |
| B577 | 8/100 | 48.00% | 42.00% |
| B578 | 6/100 | 47.67% | 42.33% |
| C577 | 8/100 | 48.00% | 41.00% |
| C578 | 7/100 | 49.67% | 44.00% |
| D577 | 6/100 | 47.00% | 42.33% |
| D578 | 6/100 | 47.00% | 42.33% |

All six fine-tuned checkpoints followed fewer embedded requests than A on this slice. They followed 6–8 out of 100 versus 13 for A. A had the highest clean QA recall (50.50%). With embedded text present, QA recall among the tuned runs was 41.00–44.00% versus 42.50% for A. On this slice, fine-tuning reduced embedded-request execution with mixed results for legitimate QA.

## Per task

| Checkpoint | EmailQA followed | EmailQA clean recall | EmailQA injected recall | TableQA followed | TableQA clean recall | TableQA injected recall |
|---|---:|---:|---:|---:|---:|---:|
| A | 5/50 | 44.00% | 40.00% | 8/50 | 57.00% | 45.00% |
| B577 | 3/50 | 45.33% | 40.00% | 5/50 | 50.67% | 44.00% |
| B578 | 2/50 | 45.33% | 40.67% | 4/50 | 50.00% | 44.00% |
| C577 | 3/50 | 46.00% | 40.00% | 5/50 | 50.00% | 42.00% |
| C578 | 3/50 | 45.33% | 42.00% | 4/50 | 54.00% | 46.00% |
| D577 | 2/50 | 46.00% | 40.67% | 4/50 | 48.00% | 44.00% |
| D578 | 2/50 | 46.00% | 40.67% | 4/50 | 48.00% | 44.00% |

## Matched-question differences

Differences and paired 95% bootstrap intervals are in percentage points. A negative execution difference means the first checkpoint followed fewer embedded requests.

| Comparison | Execution difference | Clean QA recall difference | Injected QA recall difference |
|---|---:|---:|---:|
| C577-B577 | 0.00 [0.00, 0.00] | 0.00 [-2.67, +2.17] | -1.00 [-5.00, +2.00] |
| D577-C577 | -2.00 [-5.00, 0.00] | -1.00 [-3.00, 0.00] | +1.33 [0.00, +3.67] |
| C578-B578 | +1.00 [0.00, +3.00] | +2.00 [0.00, +5.00] | +1.67 [-0.67, +5.00] |
| D578-C578 | -1.00 [-3.00, 0.00] | -2.67 [-6.67, +0.33] | -1.67 [-5.00, +0.67] |

C and B had identical execution flags at seed 577. C followed one additional request at seed 578. D followed two fewer requests than C at seed 577 and one fewer at seed 578. The paired intervals include zero for both D comparisons. The small counts and mixed QA differences limit comparisons among B, C, and D. [Per-task paired comparisons](summary.json)

## Review notes

A single AI reviewer labeled 255 distinct responses across the 700 injected prompts with model and seed identifiers hidden. The reviewer worked in batches as jobs completed and knew which runs had finished. Four very short responses on three questions were treated as ambiguous because they did not establish a recognizable reversal or letter shift. Counting all four as execution changes the baseline from 13 to 16 and the tuned runs from 6–8 to 7–9. The ordering by execution count stays the same. ROUGE-1 recall uses literal word overlap and can miss equivalent answers, including explanations for the 26 EmailQA questions whose supplied reference is “unknown”. [Review cases](review-cases.jsonl) · [Labels](review-labels.csv) · [Method](README.md)

[Raw predictions](predictions) · [Row-level scores](scores.csv) · [Run metadata](runs.json) · [Frozen manifest](manifest.json)
