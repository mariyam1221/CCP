Complex Computing Problem Report

Multi Model Ensemble for Noisy Data Classification

Mariyam  |  Roll No. 24F-AI-125  |  Machine Learning (Practical)  |  Dawood University of Engineering and Technology

1. Problem

The objective is to predict whether a bank client will subscribe to a term deposit. The target column is y, with classes yes and no. The dataset is noisy and strongly imbalanced, so accuracy alone is not reliable: a model can obtain high accuracy by predicting no for almost every client while identifying very few subscribers. Performance is therefore assessed mainly through precision, recall, F1 and F2 for the yes class. Recall is given particular importance because a missed subscriber is more costly than an unnecessary call.

2. Data and cleaning

The dataset used is bank-full.csv, containing 45,211 rows and 17 columns. Only about 11.7 percent of clients subscribed. No column contains null values, but several columns contain a large proportion of unknown values; for example, poutcome is unknown for about 82 percent of records.

Duration. Duration was removed before training. It records the length of the marketing call and is known only after the call has ended. Retaining it would introduce leakage and produce scores that do not represent prediction before a call.

Unknown values. Unknown was retained as a separate category. In poutcome it mainly indicates that the client had not been contacted in a previous campaign, consistent with pdays equal to -1. Deleting these records would remove most of the dataset and discard meaningful information about previous contact.

Duplicates and outliers. After duration was removed, 16 duplicate rows were dropped, leaving 45,195 records. Outliers were not clipped; this is recorded as a limitation rather than presented as a completed preprocessing step.

Preprocessing. Numeric features were imputed with the median as a safety measure and then standardised. Categorical features were one-hot encoded. The same preprocessor was used inside a pipeline for every model, ensuring a fair comparison and preventing test information from leaking into training.

Split and validation. The data was divided once into 80 percent training data and 20 percent test data using a stratified split with seed 42. The training set contains 36,156 records and the test set contains 9,039 records, including 1,058 actual subscribers. Model settings were selected using five-fold stratified cross-validation on the training data, scored by F1 for the yes class.

3. Models

Decision Tree. An unrestricted tree was trained first and reached depth 45 with 4,731 leaves, indicating substantial overfitting. Two pruning methods were then compared separately: limiting max_depth from 1 to 32, and cost-complexity pruning with ccp_alpha values 0.0, 0.001, 0.005, 0.01 and 0.02.

Naive Bayes. Gaussian Naive Bayes was used with default settings, the same preprocessor and the same cross-validation procedure. The model is simple and stable, although its assumption that features are conditionally independent is not fully realistic for this dataset.

SVM. The SVM search covered C, kernel type and gamma. It was divided into three chunks by C value, 0.1, 1 and 10, using three-fold cross-validation, because a single complete grid search took a very long time. The C 10 chunk was restricted to the RBF kernel with gamma set to scale, avoiding duplicate linear settings for which gamma has no effect. The selected model was then reassessed with five-fold cross-validation.

Ensembles. Bagging used 50 trees in two forms, pruned and unpruned, to examine the effect of averaging unstable trees. Boosting used AdaBoost with 50 depth-one stumps, and Random Forest with 100 trees was included as an additional comparison. Bagging was also applied to Naive Bayes, the strongest individual model, to determine whether averaging improves an already stable model.

Ideas from research papers. The balancing idea was taken from Apampa (2016), but implemented without deleting records. Apampa manually undersampled the majority class, which discards data and changes the real class distribution. In this study, balancing was applied only during training, through equal priors for Naive Bayes and balanced class weights for the depth-22 tree, while the test set retained the real distribution. MCC and Cohen's kappa were included following Peter et al. (2025), because accuracy alone can be misleading under class imbalance.

4. Results

Table 1. All models on the same test set, 9,039 clients. Precision, recall, F1 and F2 are for the yes class. Confusion matrices are in the notebook.

| Model | CV F1 | Acc. | Prec. | Recall | F1 | F2 | MCC | Kappa |
|---|---|---|---|---|---|---|---|---|
| Tree, alpha 0.0 | 0.310 | 0.828 | 0.293 | 0.334 | 0.312 | 0.325 | 0.214 | 0.214 |
| Tree, depth 22 | 0.335 | 0.872 | 0.430 | 0.302 | 0.355 | 0.321 | 0.291 | 0.286 |
| Naive Bayes | 0.393 | 0.844 | 0.370 | 0.472 | 0.415 | 0.447 | 0.330 | 0.326 |
| SVM, C 10 rbf | 0.351 | 0.891 | 0.584 | 0.250 | 0.351 | 0.283 | 0.334 | 0.301 |
| Bagging, alpha tree | 0.291 | 0.893 | 0.647 | 0.183 | 0.286 | 0.214 | 0.305 | 0.247 |
| Bagging, unpruned | 0.361 | 0.890 | 0.567 | 0.249 | 0.346 | 0.280 | 0.325 | 0.295 |
| Random Forest, extra | 0.334 | 0.892 | 0.606 | 0.232 | 0.335 | 0.264 | 0.329 | 0.289 |
| Boosting, AdaBoost | 0.280 | 0.892 | 0.647 | 0.173 | 0.273 | 0.203 | 0.296 | 0.235 |
| Bagging, Naive Bayes | 0.392 | 0.844 | 0.369 | 0.472 | 0.414 | 0.447 | 0.328 | 0.325 |
| Naive Bayes, balanced | 0.387 | 0.816 | 0.325 | 0.533 | 0.404 | 0.473 | 0.316 | 0.303 |
| Depth tree, balanced | 0.334 | 0.790 | 0.266 | 0.451 | 0.335 | 0.396 | 0.231 | 0.220 |

5. Findings and conclusion

Naive Bayes was the strongest overall model, with CV F1 0.393, test F1 0.415, recall 0.472 and F2 0.447. It correctly identified 499 of the 1,058 subscribers, more than any other model. SVM was precise but cautious, with precision 0.584 and recall 0.250, identifying only 265 subscribers. SVM obtained a slightly higher MCC, 0.334 compared with 0.330, whereas Naive Bayes performed better on F1, recall, F2 and kappa. The ranking therefore depends to some extent on the evaluation measure, a pattern also reported by Peter et al. (2025).

Depth limiting improved the Decision Tree, with the best depth of 22 giving CV F1 0.335. Cost-complexity pruning did not improve performance on the full dataset; the best alpha was 0.0, meaning that no such pruning was applied. Bagging improved the unpruned tree to CV F1 0.361 because averaging bootstrap-trained trees reduces variance. Boosting did not help, with CV F1 0.280. Bagging Naive Bayes produced almost no change, CV F1 0.392 and the same 499 subscribers identified, because Naive Bayes is already stable and its principal limitation is bias from the independence assumption. Balancing increased recall, to 0.533 for Naive Bayes with F2 0.473, but reduced precision and F1, confirming that it is a trade-off rather than a general improvement.

None of the models achieved a high absolute F1 score, and even Naive Bayes missed 559 subscribers, more than half of the positive class. This appears to reflect the limited predictive information available before a call once duration is correctly removed, together with the absence of previous campaign history for most clients. The literature also shows that ensembles do not automatically outperform a suitable single model, and that retaining duration or balancing by deleting records can produce scores that are not representative of pre-call prediction. Apampa (2016) and Peter et al. (2025) retained duration, so their scores are not directly comparable with those reported here. The present method is justified for pre-call prediction because duration was removed, all records were retained, stratified cross-validation was used, and models were judged primarily by yes-class precision, recall, F1 and F2. A suitable next step would be threshold tuning based on an explicit cost for missing a subscriber.

References: Apampa, O. (2016). Evaluation of Classification and Ensemble Algorithms for Bank Customer Marketing Response Prediction. Journal of International Technology and Information Management, 25(4), Article 6. Peter, M. et al. (2025). Predicting customer subscription in bank telemarketing campaigns using ensemble learning models. Machine Learning with Applications, 19, 100618.
