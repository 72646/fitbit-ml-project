# Fitbit Calorie Burn Prediction & Workout Pattern Clustering

## Project Overview
This project builds a machine learning system to analyze fitness workout data.

The objectives are:
1. Predict calories burned using regression models.
2. Discover workout behavior patterns using clustering techniques.

The project demonstrates both **supervised and unsupervised machine learning** applied to fitness analytics.

---

## Dataset
The dataset contains **14,102 workout records** with **19 features** including:

- Age
- Gender
- Weight
- Height
- Heart rate metrics
- Workout duration
- Hydration level
- Experience level
- MET based fitness indicators

Target variable:

Calories_Burned (kcal)

---

## Machine Learning Models

### Regression Models
- Linear Regression
- Ridge Regression
- Lasso Regression
- K-Nearest Neighbors
- Decision Tree
- Random Forest
- Support Vector Regression

Evaluation Metrics:
- MAE
- RMSE
- R² Score

Best Performance:
R² ≈ 0.99

---

### Clustering Models
- StandardScaler
- PCA
- KMeans Clustering

Evaluation Metric:

Silhouette Score ≈ 0.38

---

## Project Structure

fitbit-project/

data/ → dataset  
src/ → python source code  
reports/ → project report  

Main scripts:

- eda.py
- regression.py
- clustering.py
- main.py

---

## How to Run

Activate virtual environment:
