# Final Random Forest — Focused 1 at 0.50

Focused 1 was locked before reading the historical evaluation partitions. The fit is byte-identical to the previously selected artifact. No refit or model selection was performed.
The largest absolute train–CV gap across Accuracy, F1, ROC-AUC, Precision and Recall was 0.01652. The model met the 0.02 ceiling; the 0.01 preference was not achieved.
Historical validation and H2 results are retrospective. TotalOfSpecialRequests retains its booking-time assumption.
Forest-only fold timing is archived. Full pipeline fit time for this checkpoint was not recorded; this update did not refit it.

## Grouped development and gaps

```text
                        CV_Accuracy  CV_Balanced_Accuracy  CV_Precision  CV_Recall    CV_F1  CV_ROC_AUC    CV_AP  CV_PR_AUC_trapezoidal  Gap_Accuracy  Gap_Balanced_Accuracy  Gap_Precision  Gap_Recall   Gap_F1  Gap_ROC_AUC   Gap_AP  Gap_PR_AUC_trapezoidal  CV_SD_Accuracy  CV_SD_Balanced_Accuracy  CV_SD_Precision  CV_SD_Recall  CV_SD_F1  CV_SD_ROC_AUC  CV_SD_AP  CV_SD_PR_AUC_trapezoidal  CV_Brier  Gap_Brier
Model                                                                                                                                                                                                                                                                                                                                                                                                                   
Original 21                 0.79798               0.73278       0.70589    0.56808  0.62948     0.85048  0.72774                0.73013       0.19609                0.25926        0.28756     0.41881  0.36068      0.14926  0.27171                 0.26933         0.00632                  0.00633          0.01595       0.00837   0.00986        0.00471   0.01362                   0.01365   0.13867   -0.11721
Compact 13                  0.79822               0.73682       0.69982    0.58172  0.63529     0.85021  0.73217                0.73213       0.16530                0.20987        0.27338     0.32243  0.30211      0.14555  0.25859                 0.25864         0.00728                  0.00722          0.01719       0.00799   0.01114        0.00537   0.01273                   0.01274   0.13902   -0.09243
Regularized 13              0.80011               0.73648       0.70824    0.57575  0.63511     0.85524  0.73812                0.73806       0.11907                0.14728        0.21953     0.21852  0.22074      0.11914  0.21277                 0.21284         0.00832                  0.00786          0.02064       0.00734   0.01229        0.00452   0.01193                   0.01193   0.13690   -0.06769
Unweighted selected 13      0.79898               0.73685       0.70293    0.57994  0.63547     0.85417  0.73712                0.73705       0.07715                0.09570        0.14198     0.14258  0.14346      0.09611  0.16316                 0.16322         0.00675                  0.00563          0.01796       0.00517   0.00882        0.00479   0.01132                   0.01132   0.13726   -0.04650
Previous weighted 13        0.79814               0.74346       0.68901    0.60535  0.64441     0.85430  0.73708                0.73701       0.08135                0.10147        0.13969     0.15230  0.14717      0.09813  0.16624                 0.16630         0.00757                  0.00635          0.01822       0.00480   0.00977        0.00413   0.01166                   0.01166   0.13758   -0.04849
Final Focused 1             0.79009               0.72753       0.68311    0.56951  0.62112     0.84303  0.71566                0.71558       0.00858                0.01083        0.01573     0.01652  0.01633      0.01534  0.02393                 0.02399         0.00759                  0.00729          0.01768       0.00724   0.01115        0.00566   0.01163                   0.01163   0.14372   -0.00586
```

## Historical evaluation

```text
                 Model                Partition  Rows  Threshold  Accuracy  Balanced_Accuracy  Precision  Recall      F1  ROC_AUC   Brier      AP  PR_AUC_trapezoidal   TN  FP   FN   TP
           Original 21               Validation  5304        0.5   0.80977            0.74563    0.73218 0.58365 0.64953  0.86207 0.13287 0.75326             0.75564 3360 342  667  935
            Compact 13               Validation  5304        0.5   0.80882            0.74921    0.72105 0.59863 0.65416  0.86051 0.13292 0.75520             0.75516 3331 371  643  959
        Regularized 13               Validation  5304        0.5   0.81278            0.74903    0.73882 0.58801 0.65485  0.86601 0.13083 0.76139             0.76131 3369 333  660  942
Unweighted selected 13               Validation  5304        0.5   0.81203            0.75097    0.73145 0.59675 0.65727  0.86457 0.13170 0.75930             0.75921 3351 351  646  956
  Previous weighted 13               Validation  5304        0.5   0.81033            0.75453    0.71752 0.61361 0.66151  0.86552 0.13172 0.76000             0.75991 3315 387  619  983
       Final Focused 1               Validation  5304        0.5   0.79845            0.73257    0.70804 0.56617 0.62921  0.85196 0.13952 0.73546             0.73537 3328 374  695  907
           Original 21 H2 retrospective holdout 10608        0.5   0.80147            0.73535    0.71580 0.56835 0.63361  0.84859 0.13866 0.72906             0.73131 6681 723 1383 1821
            Compact 13 H2 retrospective holdout 10608        0.5   0.80138            0.74113    0.70489 0.58895 0.64173  0.85189 0.13791 0.73495             0.73495 6614 790 1317 1887
        Regularized 13 H2 retrospective holdout 10608        0.5   0.80213            0.73892    0.71193 0.57928 0.63879  0.85561 0.13653 0.73907             0.73902 6653 751 1348 1856
Unweighted selected 13 H2 retrospective holdout 10608        0.5   0.80053            0.73981    0.70375 0.58645 0.63977  0.85520 0.13673 0.73897             0.73892 6613 791 1325 1879
  Previous weighted 13 H2 retrospective holdout 10608        0.5   0.80138            0.74759    0.69430 0.61174 0.65041  0.85466 0.13750 0.73602             0.73597 6541 863 1244 1960
       Final Focused 1 H2 retrospective holdout 10608        0.5   0.78479            0.72092    0.67280 0.55961 0.61101  0.83789 0.14574 0.70904             0.70899 6532 872 1411 1793
```

## Verification

               Partition  Rows Reloaded Shared_and_input_validation
              Validation  5304     PASS                        PASS
H2 retrospective holdout 10608     PASS                        PASS

## Full fitted Train–Validation–Test comparison

The exact saved Focused 1 pipeline scored the complete development training roster,
validation and historical H2 at 0.50. No refitting or model selection was performed.

```text
                       Rows  Accuracy  Precision    Recall        F1   ROC_AUC  Balanced_Accuracy        AP  PR_AUC_trapezoidal     Brier
Partition                                                                                                                                
Train                 37130  0.796499   0.696235  0.578778  0.632097  0.853929           0.734749  0.733447            0.733437  0.139525
Validation             5304  0.798454   0.708041  0.566167  0.629206  0.851964           0.732570  0.735459            0.735365  0.139523
Test (historical H2)  10608  0.784785   0.672795  0.559613  0.611007  0.837888           0.720919  0.709037            0.708991  0.145744
```

Absolute gaps below compare the full fitted training scores with validation only.

```text
           Absolute_Train_Validation_gap  Limit  Below_0.02
Metric                                                     
Accuracy                        0.001955   0.02        True
Precision                       0.011805   0.02        True
Recall                          0.012611   0.02        True
F1                              0.002891   0.02        True
ROC_AUC                         0.001964   0.02        True
```

**All five gaps are strictly below 0.02.** The largest is Recall at
0.012611. The separate maximum grouped
Train–CV gap also improved from 0.15230 for the preceding weighted forest to 0.01652
for Focused 1. These checks support reduced overfitting on the measured splits;
they do not establish zero overfitting or independent test performance.
