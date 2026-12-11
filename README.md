# 🚢 Titanic Survival Prediction

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white&style=for-the-badge)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white&style=for-the-badge)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD?style=for-the-badge)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white&style=for-the-badge)

This project applies **machine learning and deep learning** techniques to predict passenger survival in the RMS Titanic disaster. Using the **Titanic dataset from Kaggle**, we explore data cleaning, feature engineering, model training, and evaluation to build predictive models.

---

## 📊 Dataset Overview

* **Rows:** 891 passengers
* **Target:** `Survived` (0 = No, 1 = Yes)
* **Key Features:**

  * `Pclass`: passenger class (1st, 2nd, 3rd)
  * `Sex`: gender
  * `Age`: age in years (with missing values)
  * `SibSp`: siblings/spouses aboard
  * `Parch`: parents/children aboard
  * `Fare`: ticket price
  * `Embarked`: port of embarkation (C/Q/S)

---

## ⚙️ Data Preprocessing

* Filled missing **Age** with median.
* Filled missing **Embarked** with mode.
* Dropped **Cabin** (too many missing values).
* Created new features:

  * **FamilySize** = `SibSp + Parch + 1`
  * **IsAlone** (binary flag)
  * **Title** extracted from names (Mr, Mrs, Miss, etc.).
* Encoded categorical variables (`Sex`, `Embarked`, `Title`).
* Scaled continuous features (`Age`, `Fare`) for distance-based models.

---

## 🤖 Models Used

* **Baseline Models:**

  * Logistic Regression
  * Random Forest
  * Gradient Boosting
  * SVM
  * KNN
  * Naive Bayes

* **Advanced Models:**

  * **XGBoost** (with hyperparameter tuning & class imbalance handling)
  * **Stacking Ensemble** (Random Forest + Gradient Boosting + XGBoost, meta-learner = Logistic Regression)
  * **Neural Network** (Keras Sequential with hidden layers)

---

## 📈 Results

| Model               | Accuracy (Test Set) |
| ------------------- | ------------------- |
| Logistic Regression | 0.782               |
| Random Forest       | 0.832               |
| Gradient Boosting   | 0.838               |
| SVM                 | 0.832               |
| KNN                 | 0.804               |
| Naive Bayes         | 0.782               |
| **XGBoost (tuned)** | **0.855**           |
| Stacking Ensemble   | 0.844               |
| Neural Network      | \~0.81              |

✅ **Best Model:** XGBoost with class imbalance handling (Accuracy ≈ **85.5%**)

---

## 🔑 Key Insights

* **Sex** and **Title** were among the strongest predictors of survival.
* **Scaling** significantly improved performance for SVM and KNN.
* Handling **class imbalance** in XGBoost boosted test accuracy.
* Ensemble methods (Stacking) gave performance close to the best single tuned model.

---

## 📂 Project Structure

```
titanic_survival_prediction/
├── titanic.ipynb          # Preprocessing, feature engineering, models, evaluation
├── Titanic-Dataset.csv    # Dataset
└── README.md
```

---

## 🚀 How to Run

```bash
git clone https://github.com/fns12/titanic_survival_prediction.git
cd titanic_survival_prediction

pip install pandas numpy matplotlib seaborn scikit-learn xgboost tensorflow jupyter
jupyter notebook titanic.ipynb
```

---

## 🛠️ Tech Stack

* **Python** (Pandas, NumPy, Matplotlib, Scikit-learn, XGBoost, TensorFlow/Keras)
* **Jupyter Notebook** for analysis and visualization

---

## 📌 Next Steps

* Try more feature engineering (e.g., ticket grouping, cabin deck extraction).
* Experiment with **cross-validation** and **ensemble blending**.
* Deploy the best model with **Streamlit/Flask** for interactive predictions.

---

## 🔗 Related

* [Titanic-Dataset-Analysis-with-PCA](https://github.com/fns12/Titanic-Dataset-Analysis-with-PCA): EDA and PCA on the same dataset.
