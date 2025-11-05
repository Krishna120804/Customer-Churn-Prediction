# 🏦 Bank Customer Churn Prediction

## 🎯 Project Overview

This project analyzes a bank's customer data to identify key factors that lead to customer churn (customers leaving the bank). It uses exploratory data analysis (EDA) to find patterns and then builds and evaluates two machine learning models (Decision Tree and Random Forest) to predict whether a customer will churn.

## 💾 Dataset

The dataset is a sample from a Kaggle dataset containing 10,000 records of bank customers. The key features used for analysis and prediction include:

* **CreditScore:** The customer's credit score
* **Geography:** The customer's location (France, Spain, Germany)
* **Gender:** The customer's gender
* **Age:** The customer's age
* **Tenure:** Number of years the customer has been with the bank
* **Balance:** The customer's bank balance
* **NumOfProducts:** Number of bank products the customer uses
* **HasCrCard:** Whether the customer has a credit card (1 = Yes, 0 = No)
* **IsActiveMember:** Whether the customer is an active member (1 = Yes, 0 = No)
* **EstimatedSalary:** The customer's estimated salary
* **Churn (Target):** Whether the customer churned (1 = Yes, 0 = No)

---

## 🔧 Project Workflow

The project follows these key steps:

1.  **Data Loading:** The `churn.csv` dataset is loaded into a pandas DataFrame.
2.  **Data Cleaning:**
    * Irrelevant columns (`RowNumber`, `CustomerId`, `Surname`) are dropped.
    * The dataset is checked for null values (none found) and duplicates (none found).
    * The `Exited` column is renamed to `Churn` for better clarity.
3.  **Exploratory Data Analysis (EDA):**
    * Visualizations are created to understand the distribution of the data and its relationship with the 'Churn' variable.
4.  **Feature Engineering:**
    * Categorical features (`Geography`, `Gender`) are converted into numerical values using `LabelEncoder`.
    * Continuous numerical features (`CreditScore`, `Balance`, `EstimatedSalary`) are scaled using `StandardScaler` to normalize their range.
5.  **Model Training:**
    * The data is split into a 70% training set and a 30% test set.
    * Two models are trained: **Decision Tree Classifier** and **Random Forest Classifier**.
    * `GridSearchCV` is used to find the best hyperparameters for both models to optimize their performance.
6.  **Model Evaluation:**
    * The models are evaluated on the unseen test data using Classification Reports, Confusion Matrices, and Accuracy Scores.

---

## 📊 Key Insights from EDA

* **Imbalanced Data:** The dataset is imbalanced. Only **20.4%** of customers churned, while 79.6% were retained.
* **Age:** Age is a strong predictor. The **40-50 age group** has the highest churn rate.
* **Geography:** Customers from **Germany** have a significantly higher rate of churn compared to those from France or Spain.
* **Balance:** Churn is high for customers with a **zero balance** but is also surprisingly high for customers with a large balance (approx. 100k-150k).
* **Number of Products:** Customers with **3 or 4 products** have a very high churn rate, suggesting they might be dissatisfied or the products are not well-integrated.
* **Active Status:** As expected, **non-active members** are far more likely to churn.
* **Weak Predictors:** `CreditScore`, `HasCrCard`, and `EstimatedSalary` did not show a strong correlation with customer churn.

---

## 🤖 Modeling and Results

Both models were tuned for optimal performance and evaluated on the test set.

### 1. Decision Tree Classifier
* **Best Parameters:** `{'criterion': 'gini', 'max_depth': 6, 'min_samples_leaf': 10}`
* **Test Accuracy:** **86.1%**
* **Recall (for Churn=1):** 39% (The model identified 39% of all actual churners)

### 2. Random Forest Classifier
* **Best Parameters:** `{'criterion': 'entropy', 'max_depth': 10, 'min_samples_leaf': 8}`
* **Test Accuracy:** **86.8%**
* **Recall (for Churn=1):** 41% (The model identified 41% of all actual churners)

---

## 🏁 Conclusion

Both models performed well with similar accuracies. The **Random Forest Classifier (86.8% accuracy)** showed a slight performance advantage over the Decision Tree (86.1% accuracy).

The analysis successfully identified key churn drivers, including **age, geography, bank balance, number of products, and active member status**. The models' low recall suggests that while overall accuracy is high (due to the imbalanced data), the bank would need to use more advanced techniques (like oversampling/undersampling) if the primary goal is to catch a *higher percentage* of customers who are about to leave.

## 🛠️ Technologies Used

* Python 3
* pandas
* numpy
* matplotlib
* seaborn
* scikit-learn (sklearn)