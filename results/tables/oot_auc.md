| analysis | model | auc | ci_low | ci_high | brier | mean_pred | observed_rate | share_boot_positive |
|---|---|---|---|---|---|---|---|---|
| main_6m_window | baseline | 0.7571 | 0.6403 | 0.8617 | 0.0699 | 0.1373 | 0.0766 |  |
| main_6m_window | main | 0.9120 | 0.8320 | 0.9759 | 0.0407 | 0.1235 | 0.0766 |  |
| main_6m_window | R1_l2_baseline | 0.7228 | 0.5822 | 0.8503 | 0.0733 | 0.1337 | 0.0766 |  |
| main_6m_window | R1_l2_main | 0.9210 | 0.8477 | 0.9795 | 0.0413 | 0.1202 | 0.0766 |  |
| main_6m_window | R2_gbm_baseline | 0.6373 | 0.5188 | 0.7505 | 0.0837 | 0.1328 | 0.0766 |  |
| main_6m_window | R2_gbm_main | 0.9058 | 0.8285 | 0.9671 | 0.0590 | 0.1284 | 0.0766 |  |
| main_6m_window | delta: main - baseline | 0.1550 | 0.0243 | 0.2865 |  |  |  | 0.9910 |
| main_6m_window | delta: R1_l2_main - R1_l2_baseline | 0.1981 | 0.0536 | 0.3492 |  |  |  | 0.9965 |
| main_6m_window | delta: R2_gbm_main - R2_gbm_baseline | 0.2685 | 0.1296 | 0.4054 |  |  |  | 1.0000 |
