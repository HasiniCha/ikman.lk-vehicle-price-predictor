# Ikman.lk Vehicle Price Predictor

A machine learning project that predicts vehicle prices using data scraped from [Ikman.lk](https://ikman.lk).

## Overview

- Obtained dataset-vehicle listings from Ikman.lk
- Cleaned and preprocessed the data
- Trained a **HistGradientBoosting Regressor** model
- Built a web app to predict vehicle prices

## Project Structure

```
├── Scrapper.py          # Web scraper for Ikman.lk
├── preprocess.py        # Data cleaning & preprocessing
├── train_pipeline.py    # Model training & evaluation
├── app.py               # Web app (Flask/Streamlit)
├── outputs/
│   ├── model/           # Saved models
│   ├── plots/           # EDA & evaluation plots
│   └── *.csv            # Metrics & results
└── vehicle_dataset_New/ # Raw scraped data
```

## How to Run

```bash

# Run app
python app.py
```

## Tech Stack

- Python, Scikit-learn, SHAP
- Pandas, Matplotlib, Seaborn
- Streamlit / Flask

## Dataset

Ikman.lk— Sri Lankan vehicle listings.