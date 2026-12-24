# Customer Churn Prediction & Analytics

An end-to-end Machine Learning project that analyzes customer behavior, identifies churn patterns, and predicts the likelihood of customers discontinuing a service.

## 1. Project Overview

Customer churn occurs when customers stop using a company's products or services. Predicting churn helps businesses identify customers who may leave and take proactive steps to improve customer retention.

This project uses the IBM Telco Customer Churn dataset to perform exploratory data analysis, preprocess customer information, train machine learning classification models, and predict customer churn.

## 2. Project Objectives

- Analyze customer data to identify churn patterns.
- Perform data cleaning and preprocessing.
- Visualize relationships between customer attributes and churn.
- Train and compare multiple Machine Learning classification models.
- Evaluate model performance using classification metrics.
- Select the best-performing model for churn prediction.

## 3. Technologies Used

- **Programming Language:** Python
- **Environment:** Google Colab
- **Libraries:** Pandas, NumPy, Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Model Serialization:** Joblib

## 4. Dataset

**IBM Telco Customer Churn Dataset**

The dataset contains 7,043 customer records and 21 columns, including customer demographics, subscribed services, contract details, tenure, and billing information.

**Target Variable:** `Churn`

- `Yes` – Customer discontinued the service.
- `No` – Customer continued using the service.

## 5. Project Workflow

1. **Data Collection:** Loaded the IBM Telco Customer Churn dataset.
2. **Data Cleaning:** Removed the customer ID column, converted `TotalCharges` into a numerical format, and handled missing values.
3. **Exploratory Data Analysis:** Visualized churn distribution, churn across contract types, and monthly charges in relation to churn.
4. **Data Preprocessing:** Applied median imputation and standardization to numerical features, and mode imputation and one-hot encoding to categorical features.
5. **Train-Test Split:** Divided the dataset into 80% training data and 20% testing data, using stratified sampling.
6. **Model Training:** Trained two classification algorithms using Scikit-learn pipelines.
7. **Model Evaluation:** Compared both models using accuracy, precision, recall, F1-score, and ROC-AUC.
8. **Model Selection:** Selected Logistic Regression based on its overall performance.
9. **Prediction:** Generated churn predictions and estimated churn probabilities for individual customers.
10. **Model Saving:** Saved the selected model, including its preprocessing pipeline, using Joblib.

## 6. Machine Learning Models

Two classification models were trained and evaluated:

### Model 1: Logistic Regression
- Used as a baseline classification model.
- Trained with a preprocessing pipeline.
- Achieved better overall performance across the evaluated metrics.

### Model 2: Random Forest Classifier
- Used an ensemble of 200 decision trees.
- Applied balanced class weights to account for class imbalance.
- Evaluated against Logistic Regression using the same training and testing split.

## 7. Model Performance Comparison

Both models were evaluated on the same test dataset.

| Evaluation Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 80.28% | 77.44% |
| Precision | 66.10% | 60.07% |
| Recall | 52.42% | 44.09% |
| F1-Score | 58.47% | 50.85% |
| ROC-AUC | 84.03% | 81.49% |

### Final Model Selection

After comparing both models, **Logistic Regression was selected as the final model** because it achieved better results across all five evaluation metrics.

It achieved an accuracy of 80.28% and a ROC-AUC score of 84.03%.

The selected Logistic Regression pipeline was saved as `churn_model.pkl` for future predictions.

## 8. Confusion Matrix

The Logistic Regression model produced the following results on the test dataset:

| Actual / Predicted | No Churn | Churn |
|---|---:|---:|
| No Churn | 933 | 100 |
| Churn | 177 | 195 |

This provides a closer look at the model's correct predictions and classification errors.

## 9. Individual Customer Prediction

The final model can:
- Predict whether a customer is likely to churn.
- Estimate the probability of customer churn.
- Process customer information through the saved preprocessing pipeline before prediction.

## 10. Project Structure

```text
Customer-Churn-Prediction-Analytics/
│
├── Customer_Churn_Analysis.ipynb
├── churn_model.pkl
├── requirements.txt
└── README.md
```

## 11. How to Run the Project

### Clone the repository

```bash
git clone https://github.com/Shanmukha736/Customer-Churn-Prediction-Analytics.git
```

### Navigate to the project directory

```bash
cd Customer-Churn-Prediction-Analytics
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the notebook

Open `Customer_Churn_Analysis.ipynb` using Jupyter Notebook or upload it to Google Colab.

Execute the notebook cells sequentially to reproduce the data analysis, preprocessing, model training, evaluation, and predictions.

## 12. Future Enhancements

- Develop an interactive customer churn analytics dashboard.
- Build a REST API for real-time churn predictions.
- Implement feature importance and SHAP-based model explainability.
- Experiment with hyperparameter tuning and additional classification algorithms.
- Develop customer retention strategies based on churn predictions.

## 13. Author

**Salagrama Shanmukha Chintamani Sharma**

B.Tech – Computer Science and Engineering  
KL University

**GitHub:** [Shanmukha736](https://github.com/Shanmukha736)
