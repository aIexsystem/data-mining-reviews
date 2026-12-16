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
- metrics and insights
- report

## Structure

```
data/raw/          original csv (not in git)
data/processed/    cleaned data
reports/figures/   saved plots
src/               python scripts, run in order (01, 02, ...)
```

## How to run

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
```
