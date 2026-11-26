# Metryki: mi_main (N = 106)

above_chance = odsetek osób istotnie powyżej szansy (dwumianowy, p < 0,05).

| pipeline | acc | sensitivity | specificity | f1 | auc | above_chance | acc_ci_lo | acc_ci_hi | median_acc |
|---|---|---|---|---|---|---|---|---|---|
| eegnet|zscore_subject_channel | 0.666 | 0.644 | 0.688 | 0.641 | 0.734 | 0.491 | 0.641 | 0.692 | 0.632 |
| csp_lda|euclidean_alignment | 0.662 | 0.656 | 0.668 | 0.657 | 0.706 | 0.509 | 0.633 | 0.691 | 0.64 |
| ts_lr|euclidean_alignment | 0.645 | 0.632 | 0.659 | 0.635 | 0.693 | 0.481 | 0.617 | 0.673 | 0.622 |

## Wilcoxon dla par (korekta Holma)

| a | b | mean_diff | ci_lo | ci_hi | p_raw | p_holm |
|---|---|---|---|---|---|---|
| eegnet|zscore_subject_channel | csp_lda|euclidean_alignment | 0.00451 | -0.0122 | 0.0209 | 0.393 | 0.393 |
| eegnet|zscore_subject_channel | ts_lr|euclidean_alignment | 0.0212 | 0.00316 | 0.0384 | 0.00443 | 0.0133 |
| csp_lda|euclidean_alignment | ts_lr|euclidean_alignment | 0.0167 | 0.00512 | 0.0277 | 0.0064 | 0.0133 |

## Friedman: chi2 = 12.10, p = 0.00236 (CD_0.05 = 0.322)

Średnie rangi (1 = najlepszy):

| pipeline | rank |
|---|---|
| eegnet|zscore_subject_channel | 1.83 |
| csp_lda|euclidean_alignment | 1.9 |
| ts_lr|euclidean_alignment | 2.26 |

## Nemenyi (post-hoc)

| a | b | rank_diff | p |
|---|---|---|---|
| eegnet|zscore_subject_channel | csp_lda|euclidean_alignment | 0.066 | 0.88 |
| eegnet|zscore_subject_channel | ts_lr|euclidean_alignment | 0.429 | 0.00506 |
| csp_lda|euclidean_alignment | ts_lr|euclidean_alignment | 0.363 | 0.0223 |
