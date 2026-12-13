Complex Computing Problem Report

Multi Model Ensemble for Noisy Data Classification

Mariyam  |  Roll No. 24F-AI-125  |  Machine Learning (Practical)  |  Dawood University of Engineering and Technology

1. Problem

I have to predict if a bank client will subscribe to a term deposit or not. The target column is y, yes or no. The data is noisy and most clients say no, so accuracy alone can look good even when the model finds almost no subscribers. That is why I mainly check precision, recall, F1 and F2 for the yes class. Recall matters most to me, because missing a real subscriber is costlier than one wasted call.

2. Data and cleaning

I used bank-full.csv. It has 45,211 rows and 17 columns. Only about 11.7 percent say yes. There are no null values, but there is a lot of unknown information, for example poutcome is unknown for about 82 percent of clients.

Duration. I removed duration. Duration is the length of the call, so it is known only after the call ends. Keeping it would be cheating for deciding who to call, and it would make my scores look better than they really are.

Unknown values. I kept unknown as its own group. For poutcome, unknown mostly means the client was never contacted before, which matches pdays equal to -1. Deleting those rows would delete most of my data.

Duplicates and outliers. After removing duration, I dropped 16 duplicate rows. I did not clip outliers, and I name that as a limit of my work, not as a step I did.

Preprocessing. Numeric columns got median filling as a safety step and then scaling. Text columns got one hot encoding. I used the same preprocessor for every model, inside a pipeline, so the comparison is fair and test data does not leak into training.

Split and validation. I split the data once, 80 percent train and 20 percent test, with stratify and seed 42. Train has 36,156 clients and test has 9,039 clients, with 1,058 real subscribers in test. I used 5 fold stratified cross validation on the training data, scoring by F1 for the yes class, to choose settings.

3. Models

Decision Tree. First I grew a full tree with no limit. It reached depth 45 with 4,731 leaves, which shows it memorised training clients. Then I pruned it in two ways, limiting max_depth from 1 to 32, and cost complexity pruning with ccp_alpha values 0.0, 0.001, 0.005, 0.01 and 0.02.

Naive Bayes. I used Gaussian Naive Bayes with default settings, same preprocessor and same cross validation. It is simple and stable, even though its independence assumption is not fully true.

SVM. I searched C, kernel and gamma. The search was split into three chunks by C value, 0.1, 1 and 10, with 3 fold cross validation, because one full grid ran for a very long time. The C 10 chunk was trimmed to rbf with gamma scale only, because gamma does nothing for a linear kernel. The winner was then checked with 5 fold cross validation.

Ensembles. Bagging used 50 trees, once with a pruned tree and once with an unpruned tree. Boosting used AdaBoost with 50 stumps. Random Forest with 100 trees was an extra check. I also bagged my best model, Naive Bayes, with 50 copies, to check if bagging helps a stable model.

Ideas from research papers. From Apampa (2016) I took the balancing idea, but I did it in a cleaner way. They deleted most no rows in Excel to balance the classes. I balanced only the training side, with equal priors for Naive Bayes and class weight balanced for the depth 22 tree, so no rows were deleted and the test set stayed at the real ratio. From Peter et al. (2025) I took MCC and kappa, because accuracy can mislead on imbalanced data.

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

5. What I found and what I learned

Naive Bayes is my best model. It has the best CV F1, 0.393, test F1 0.415, recall 0.472 and F2 0.447, and it found 499 of the 1,058 real subscribers, more than any other model. SVM is precise but cautious, precision 0.584 but recall only 0.250, so it found only 265 subscribers. By MCC, SVM is slightly ahead, 0.334 against 0.330, but by F1, recall, F2 and kappa, Naive Bayes is ahead. I learned that the best model can change a little with the metric, which I also saw in Peter et al. (2025).

Pruning by depth helped the tree, best depth 22, CV F1 0.335. Cost complexity pruning did not help on the full file, best alpha was 0.0, which means no pruning. Bagging helped the unpruned tree, CV F1 0.361, because a deep tree is unstable and bagging makes it stable. Boosting did not help, CV F1 0.280. Bagging Naive Bayes changed almost nothing, CV F1 0.392 and the same 499 subscribers found, because Naive Bayes is already stable and its main error is bias, which bagging cannot fix. Balancing raised recall, Naive Bayes recall went to 0.533 and F2 to 0.473, but precision and F1 fell, so it is a tradeoff, not a free win.

No model is good in the absolute sense. Even the best one misses 559 subscribers, more than half. I think this is because the information before the call is weak once duration is removed, and most clients have no previous campaign history. From the papers I learned that ensembles do not always win, and that keeping duration and balancing by deleting rows can make scores look better than they really are for pre call prediction. Apampa (2016) and Peter et al. (2025) kept duration, so their scores are not directly comparable with mine. My method is justified because I removed duration, kept all rows, used stratified cross validation, and judged by yes precision, recall, F1 and F2. A next step would be threshold tuning with a clear cost for a missed subscriber, since recall matters most here.

References: Apampa, O. (2016). Evaluation of Classification and Ensemble Algorithms for Bank Customer Marketing Response Prediction. Journal of International Technology and Information Management, 25(4), Article 6. Peter, M. et al. (2025). Predicting customer subscription in bank telemarketing campaigns using ensemble learning models. Machine Learning with Applications, 19, 100618.
