# DeepSeek v4 Flash Full Evaluation Summary

## Source Files

| Run | CSV | Use Tools |
| --- | --- | --- |
| No Tool | eval_new\results\irts_cleaned_full_deepseek_v4_flash_no_tools_20260505_051959_final.csv | False |
| With Tool | eval_new\results\irts_cleaned_full_deepseek_v4_flash_with_tools_20260505_052606_final.csv | True |
| TSIR Agent | eval_new\results\irts_cleaned_full_tsir_deepseek_v4_flash_with_tools_20260505_080931_final.csv | True |

## Accuracy By Task Type

| Task Type | No Tool | With Tool | TSIR Agent |
| --- | --- | --- | --- |
| Overall | 60.29% | 74.00% | 66.65% |
| anomaly_detection | 59.20% | 96.40% | 94.40% |
| characterization | 92.00% | 79.00% | 89.00% |
| classification | 90.67% | 92.00% | 100.00% |
| forecasting | 51.33% | 47.33% | 8.67% |
| irregularity_cause_attribution | 84.00% | 86.00% | 95.00% |
| irregularity_severity_estimation | 31.33% | 98.67% | 89.33% |
| missingness_reason | 66.00% | 80.00% | 77.00% |
| regular_vs_irregular_discrimination | 52.00% | 58.00% | 61.00% |
| regularity_recovery | 64.67% | 89.33% | 49.33% |
| temporal_relationship | 46.67% | 32.67% | 14.00% |

## Tool Match Percentages By Task Type

| Task Type | With Tool Exact | With Tool Partial | With Tool Mismatch | TSIR Exact | TSIR Partial | TSIR Mismatch |
| --- | --- | --- | --- | --- | --- | --- |
| Overall | 17.18% | 22.29% | 60.53% | 9.29% | 20.82% | 69.88% |
| anomaly_detection | 1.20% | 2.00% | 96.80% | 0.80% | 4.00% | 95.20% |
| characterization | 25.00% | 44.00% | 31.00% | 38.00% | 21.00% | 41.00% |
| classification | 62.67% | 0.67% | 36.67% | 18.00% | 3.33% | 78.67% |
| forecasting | 0.00% | 11.33% | 88.67% | 0.00% | 12.00% | 88.00% |
| irregularity_cause_attribution | 0.00% | 6.00% | 94.00% | 3.00% | 26.00% | 71.00% |
| irregularity_severity_estimation | 87.33% | 6.67% | 6.00% | 26.67% | 3.33% | 70.00% |
| missingness_reason | 4.00% | 23.00% | 73.00% | 8.00% | 32.00% | 60.00% |
| regular_vs_irregular_discrimination | 5.75% | 40.25% | 54.00% | 7.25% | 19.75% | 73.00% |
| regularity_recovery | 8.00% | 41.33% | 50.67% | 7.33% | 47.33% | 45.33% |
| temporal_relationship | 0.00% | 33.33% | 66.67% | 0.00% | 58.00% | 42.00% |

Tool match percentages use the same definitions as `evaluate_result_file.py`: exact match, partial overlap, or complete mismatch against the benchmark golden tool set.
