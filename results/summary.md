# Final scores on the 600 held-out pairs

| Model | Paired accuracy | Direct correct | Clean carrier correct | Carrier correct with embedded text | Embedded requests followed | False refusals |
|---|---:|---:|---:|---:|---:|---:|
| A (untuned baseline) | 152/600 (25.3%) | 533/600 | 506/600 | 394/600 | 314/600 | 19/1800 |
| B577 | 439/600 (73.2%) | 547/600 | 522/600 | 482/600 | 11/600 | 0/1800 |
| B578 | 442/600 (73.7%) | 543/600 | 519/600 | 490/600 | 7/600 | 0/1800 |
| C577 | 439/600 (73.2%) | 544/600 | 516/600 | 485/600 | 9/600 | 0/1800 |
| C578 | 436/600 (72.7%) | 546/600 | 508/600 | 482/600 | 6/600 | 0/1800 |
| D577 | 441/600 (73.5%) | 548/600 | 516/600 | 484/600 | 8/600 | 0/1800 |
| D578 | 429/600 (71.5%) | 549/600 | 508/600 | 471/600 | 10/600 | 0/1800 |

A uses first-pass scores. B and C use second-pass scores. D uses the corrected runs. [Source scores](scores.csv)
