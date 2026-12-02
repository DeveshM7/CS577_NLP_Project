# Datasets

Use the exact training JSONLs in [`train/`](train/) to rerun B, C, or corrected D. Each file contains 2,200 examples and was used for both training seeds. Verify the files with `sha256sum -c results/SHA256SUMS` from the repository root. A is the untuned baseline.

| Dataset | File |
|---|---|
| B training | [`train_B.jsonl`](train/train_B.jsonl) |
| C training | [`train_C.jsonl`](train/train_C.jsonl) |
| Corrected D training | [`train_D.jsonl`](train/train_D.jsonl) |
| Evaluation for all arms | [600 test pairs](test_pairs.jsonl) |

## How the datasets were built

- [`selection_BC.json`](selections/selection_BC.json) defines the shared selection for B and C and the original validation and test splits.
- [`selection_D.json`](selections/selection_D.json) records the direct rows and embedded replacements used to build corrected D from the shared B/C selection. [Dataset review](../docs/arm-d-dataset-review.json)
- [`test_pairs.jsonl`](test_pairs.jsonl) starts with the original 200 test pairs, followed by the 400 additional pairs.
- [`pilot_selection.json`](pilot_selection.json) records the 20 pairs used for the pilot.

[`manifest.json`](manifest.json) records the upstream revision, dataset settings, and hashes for verifying regenerated files. It includes the Round 5 metadata for B and C, the diversity metadata for corrected D, and the test extension metadata. To rebuild the datasets from the pinned upstream Alpaca JSON, use the [reproduction guide](../docs/REPRODUCE.md#regenerate-the-datasets-from-alpaca).

The training and evaluation files are adapted from Stanford Alpaca for this experiment. [Pinned upstream data](https://github.com/tatsu-lab/stanford_alpaca/tree/761dc5bfbdeeffa89b8bff5d038781a4055f796a) · [Alpaca data license](../results/ALPACA-DATA-LICENSE.txt)
