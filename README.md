# Customer Churn Checker

A machine learning web app that estimates how likely a bank customer is to leave the bank, using K-Nearest Neighbors.

The user enters seven customer details in a Streamlit form and receives a churn probability, a risk band (lower, moderate or higher), and how many of the most similar past customers left. The model is trained on 10,000 bank customers.

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-KNN-orange)
![Streamlit](https://img.shields.io/badge/app-Streamlit-red)

## Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [Limitations](#limitations)
- [Tech Stack](#tech-stack)


## Features

- Single-page form: enter the details, press **Check churn risk**, read the result. Nothing about the result is shown until the user submits.
- Churn probability and a colour-coded risk band.
- The K-Nearest-Neighbors evidence: how many of the most similar past customers left.
- Warning when an input lies outside the range of the training data.
- The model trains automatically on first launch if no saved model is found, and retrains if the saved model is from an older version of the code.

## Project Structure

```
churn-checker/
├── app.py                      # Streamlit application
├── train.py                    # Baselines, tuning, evaluation, saves the model
├── requirements.txt            # Python dependencies
├── src/
│   └── model.py                # Data loading, KNN pipeline, risk bands, prediction helper
├── data/
│   └── bank_customers.csv      # 10,000 customers: 7 inputs and a churn label
└── models/                     # Created by train.py (model.joblib, metrics.json)
```

## Installation

Requires Python 3.9 or newer.

```bash
git clone https://github.com/Aditya-Sonwane/Customer-Churn-Checker.git
cd churn-checker

python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate

pip install -r requirements.txt
```

## Usage

Train the model (under a minute), then start the app:

```bash
python train.py
streamlit run app.py
```

The app opens at `http://localhost:8501`. Running `train.py` first is optional: the app trains the model itself on first launch.

### Inputs

| Field | Values |
|---|---|
| Age | 18 – 92 in the data |
| Gender | Female or male |
| Country | France, Germany or Spain |
| Credit score | 350 – 850 in the data |
| Account balance | 0 – about 251,000 € in the data |
| Number of bank products | 1 – 4 |
| Active member | Yes or no |

### Output

| Estimated probability of leaving | Risk band |
|---|---|
| Under 15% | Lower |
| 15% – 40% | Moderate |
| 40% or more | Higher |

## Dataset

Bank customer churn data (public Kaggle dataset "Churn Modelling"): 10,000 customers of a bank in France, Germany and Spain, of whom 20.4% left. There are no missing values or duplicate customers.

Of the available columns, seven are used. Salary, tenure and credit-card ownership were dropped: removing them improved cross-validated accuracy for K-Nearest Neighbors, which is sensitive to uninformative features. Customer identifiers and names are not used. The origin of this dataset is not documented, so it is best treated as a realistic demonstration rather than a record of a specific bank.

## Methodology

1. **Split:** 80% training (8,000) / 20% test (2,000), stratified, `random_state=42`.
2. **Preprocessing:** numeric inputs are standardised so no measurement dominates the distance; country and gender are one-hot encoded. The scaler is inside the pipeline, so it never sees validation or test data.
3. **Model:** scikit-learn `KNeighborsClassifier` with uniform voting.
4. **Tuning:** 5-fold stratified cross-validation over K {11, 21, 31, 41, 51, 71, 101, 151} and distance type (Manhattan or Euclidean), scored by ROC AUC. Among settings within 0.002 AUC of the best, the largest K is chosen, because a larger K gives smoother, less overfitted predictions. Selected: K = 101, Euclidean distance.
5. **Evaluation:** the test set is used once. The final model is refit on all customers for the app.

## Results

Cross-validation on the training data:

| Model | Accuracy | ROC AUC |
|---|---|---|
| Always answer "stays" | 79.6% | 0.500 |
| Logistic regression | 81.1% | 0.763 |
| KNN with K = 1 | 80.4% | 0.695 |
| **KNN, K = 101 (selected)** | **84.3%** | **0.845** |

K = 1 memorises the training data (100% training accuracy) but does no better than always answering "stays" on new customers. Using K = 101 closed the gap: training accuracy is 84.7% and cross-validated accuracy is 84.3%, so the model generalises.

Test set (2,000 customers):

| Metric | Value |
|---|---|
| Accuracy | 84.8% (always answering "stays" gives 79.7%) |
| ROC AUC | 0.845 |
| Share of leavers in the moderate or higher bands | 82.1% |
| Share of all customers flagged moderate or higher | 41.2% |

How well the bands separate customers:

| Band | Share of customers | Actual churn rate |
|---|---|---|
| Lower | 58.8% | 6.2% |
| Moderate | 27.9% | 25.5% |
| Higher | 13.4% | 71.9% |

Plain accuracy is a modest headline because only 20% of customers leave. The band table is the better evidence: the higher band churns at about 12 times the rate of the lower band.

## Limitations

- **Moderate precision for one person.** Flagging customers as moderate or higher catches 82% of leavers but also flags many who stay (41% of customers are flagged against 20% who leave).
- **Unknown data origin.** The dataset is a public sample of undocumented origin, so patterns may not match a real bank.
- **Out-of-range inputs.** K-Nearest Neighbors cannot extrapolate; values outside the ranges above give unreliable results, and the app warns about them.
- **Prediction speed.** K-Nearest Neighbors compares each new customer with all stored customers. This is instant for 10,000 customers but would need a different method at much larger scale.

## Tech Stack

Python, scikit-learn, pandas, NumPy, joblib, Streamlit.

