# Thesis tables

## `generated/`

Produced by:

```bash
python code/tables/make_thesis_tables.py
```

from the released result CSVs in `results/v13` and `results/validation`.

| Table | Generated file | Source |
|---|---|---|
| 2.1 | `table2_1_conditions.csv` | experimental design |
| 2.2 | `table2_2_samples.csv` | `results/v13/PER_WORM_FEATURE_TABLE.csv` |
| 2.3 | `table2_3_simulation_steps.csv` | `DistributionOverlapDecision.py:simulate_single_particle` |
| 2.4 | `table2_4_parameter_ranges.csv` | `DistributionOverlapDecision.py:search_space` |
| 2.5 | `table2_5_metrics.csv` | loss/capture/Cliff/Holm definitions |
| 3.1 | `table3_1_spatial.csv` | `PER_WORM_FEATURE_TABLE.csv` |
| 3.2 | `table3_2_final_params.csv` | `ALL_CONDITIONS_results.csv` |
| 3.3 | `table3_3_boundary.csv` | selected parameter-boundary hits |
| 3.4 | `table3_4_pr_ablation.csv` | `hmm_pr_summary.csv`, `value_state_summary.csv` |
| 3.5 | `table3_5_model_direct.csv` | `temporal_validation_summary.csv`, `nonswitch_validation_summary.csv`, `ar1_best_params.csv` |
| 3.6 | `table3_6_high_salt.csv` | `high_salt_ctx_summary.csv` |

## `MANUAL_TABLES.md`

Tables 1.1–1.3, 3.7, 3.8 and 4.1 are conceptual/literature tables. They have
no numerical source CSV; their source is the thesis `.tex` file and the cited
literature.
