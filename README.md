# Women's Clothing Reviews - Data Mining project

Individual project for the Data Mining module.

Dataset: [Women's E-Commerce Clothing Reviews](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews) (Kaggle, about 23k reviews).

Goal: predict if a customer recommends the product from the review text, and see what people like and complain about.

## Plan

- data overview and cleaning
- preprocessing of text
- EDA
- TF-IDF features + VADER sentiment
- Naive Bayes and Logistic Regression, 5-fold CV
- metrics, ROC curves and insights
- report

## Structure

```
data/raw/          original csv (not in git)
data/processed/    cleaned data and predictions (not in git)
reports/figures/   saved plots
reports/           cv_results.csv with model scores
src/               python scripts, run in order (01, 02, ...)
```

## How to run

Tested with Python 3.13.

```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Download the csv from Kaggle and put it to `data/raw/reviews.csv`, or:

```
python -c "import kagglehub; kagglehub.dataset_download('nicapotato/womens-ecommerce-clothing-reviews', output_dir='data/raw')"
```

then rename the file to `reviews.csv`.

Run scripts from the project folder:

```
python src/01_data_overview.py
python src/02_cleaning.py
python src/03_preprocessing.py
python src/04_eda.py
python src/05_features.py
python src/06_models.py
python src/07_metrics.py
python src/08_insights.py
python src/09_roc_curve.py
```

## Results

5-fold CV, "no" = customer does not recommend (18% of reviews).

| model | accuracy | recall no | f1 no | roc auc |
|---|---|---|---|---|
| VADER only | 0.846 | 0.26 | 0.375 | 0.809 |
| Naive Bayes | 0.859 | 0.24 | 0.379 | 0.951 |
| LogReg | 0.902 | 0.57 | 0.680 | 0.955 |
| LogReg balanced | 0.897 | 0.88 | 0.755 | 0.955 |

Best model is LogReg with class_weight="balanced", it finds 88% of unhappy customers.

Main findings:
- negative reviews are mostly about fit and quality (unflattering, huge, cheap, poor) and returns
- "wanted to love" is a typical start of a negative review
- many negative reviews still use positive words, so VADER alone does not work well
- most mistakes are 3-4 star mixed reviews
