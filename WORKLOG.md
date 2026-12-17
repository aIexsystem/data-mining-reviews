# Worklog

## 09.12
- created repo and folder structure
- downloaded dataset from Kaggle (23486 rows, 11 columns)
- notebook 01: shape, types, missing values, duplicates, target
- found: 845 empty texts, 21 duplicates, target is imbalanced (82/18)
- moved from jupyter to plain .py scripts, notebook 01 is now src/01_data_overview.py

## 11.12
- 02_cleaning: removed empty texts, repeated reviews and rows without department, 22621 reviews left
- joined title and review into one text
- some texts had broken html codes (like &amp;#39;), fixed
- 03_preprocessing: lowercase, stopwords, lemmatization. kept "not", "no", "but" because they change the meaning
- average review went from about 63 to 33 words

## 12.12
- 04_eda: plots by department, age, review length, top words (in reports/figures)
- age and length almost do not differ between recommend yes and no
- words like poor, cheap, unflattering, returned are typical for "no"
- 05_features: TF-IDF (words + bigrams) and VADER sentiment scores
- VADER only baseline: accuracy 0.846 but f1 for "no" just 0.375, many negative reviews use positive words
- next: Naive Bayes and Logistic Regression with 5-fold CV

## 13.12
- 06_models: Naive Bayes, LogReg and LogReg with class_weight="balanced", stratified 5-fold CV
- tfidf inside the pipeline so there is no leakage between folds
- best f1 for "no": LogReg balanced 0.755 (NB 0.379, plain LogReg 0.68)
- results saved to reports/cv_results.csv

## 14.12
- 07_metrics: confusion matrix and classification report for LogReg balanced (cross_val_predict, same folds)
- 3597 of 4100 "no" found, 503 missed, 1833 false alarms

## 16.12
- 08_insights: words with biggest LogReg weights and look at the mistakes
- "no" words are mostly about fit, quality and returns (unflattering, cheap, returned)
- most errors are 3-4 star mixed reviews
- checked everything from a fresh clone, all scripts run without errors
- added short results to README
- 09_roc_curve: ROC curves for NB, LogReg, LogReg balanced and VADER. text models AUC 0.951-0.955, VADER 0.809

## 17.12
- final check from a fresh clone, all 9 scripts run, numbers are the same
- fixed package versions in requirements.txt
- tried keeping all reviews of the same item together in script 06. F1 for "no" barely changed, from 0.755 to 0.754
- checked why I got 401 reviews with "wanted to love" but 402 with "wanted love" in script 08. In one review the title ended with "wanted!" and the review started with "I love this dress!"
- added the confusion matrix to the report and explained how I counted words and used the VADER cut-off
