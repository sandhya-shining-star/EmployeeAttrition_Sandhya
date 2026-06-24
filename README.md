# 👥 Employee Attrition Prediction using Machine Learning

![Python](https://img.shields.io/badge/Python-3.10-blue?style=for-the-badge&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35.0-red?style=for-the-badge&logo=streamlit)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.5.0-orange?style=for-the-badge&logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

> A Machine Learning web app that predicts whether an employee is likely to leave the company — built with Python, Scikit-learn, and Streamlit.

---

## 📌 Table of Contents

- [About the Project](#about-the-project)
- [Demo](#demo)
- [Features](#features)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [How to Run](#how-to-run)
- [ML Models Used](#ml-models-used)
- [Results](#results)
- [Test Values](#test-values)
- [Tech Stack](#tech-stack)
- [Author](#author)

---

## 📖 About the Project

Employee attrition costs companies crores every year in hiring, training, and lost productivity.  
This project builds a **Machine Learning system** that predicts whether an employee is likely to leave based on factors like:

- 💰 Monthly Income
- ⏰ Overtime
- ⚖️ Work-Life Balance
- 📅 Years at Company
- 😊 Job Satisfaction

The app helps HR teams **identify at-risk employees early** and take action before losing valuable staff.

---

## 🎥 Demo

<img width="1366" height="768" alt="image" src="https://github.com/user-attachments/assets/cb9d302d-1ba1-4206-958d-b67f7e67c0b0" />
<img width="1366" height="768" alt="image" src="https://github.com/user-attachments/assets/01cf5601-8a7a-4a5b-99d2-c07e7fe444d9" />
<img width="1366" height="768" alt="image" src="https://github.com/user-attachments/assets/563308f7-1c89-4107-adec-067595efd380" />
<img width="1366" height="768" alt="image" src="https://github.com/user-attachments/assets/8f351082-86e7-4c50-a7e0-ed39f3ab5a91" />
<img width="1366" height="768" alt="image" src="https://github.com/user-attachments/assets/c7fd265b-7b5e-4d0b-a2ab-19771b995d44" />
<img width="1366" height="768" alt="image" src="https://github.com/user-attachments/assets/fd8d6f3d-7a64-40e8-aba3-b1e6369a4305" />






| Tab | Preview |
|-----|---------|
| 📊 Data Overview | Attrition rate, shape, missing values |
| 🔍 EDA | Charts by department, job role, income, work-life balance |
| 🤖 Model Training | 3 ML models trained automatically |
| 📈 Evaluation | Confusion matrix, ROC curve, feature importance |
| 🎯 Predict Employee | Enter employee details → get live attrition risk % |

---

## ✨ Features

- ✅ Upload any HR CSV dataset
- ✅ Auto data cleaning and preprocessing
- ✅ 4 interactive EDA charts
- ✅ Trains 3 ML models and compares them
- ✅ Confusion Matrix + ROC Curve visualization
- ✅ Top 10 Feature Importances
- ✅ Live single employee attrition prediction
- ✅ Risk percentage gauge bar

---

## 📦 Dataset

**IBM HR Analytics Employee Attrition Dataset**

- 🔗 [Download from Kaggle](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)
- 📁 File name: `WA_Fn-UseC_-HR-Employee-Attrition.csv`
- 📊 1,470 rows × 35 columns
- 🎯 Target column: `Attrition` (Yes / No)
- ⚠️ Imbalanced dataset: ~16% attrition rate

---

## 📁 Project Structure

```
EmployeeAttrition_YourName/
│
├── app.py                        # Main Streamlit application
├── requirements.txt              # Python dependencies
├── README.md                     # Project documentation
├── WA_Fn-UseC_-HR-Employee-Attrition.csv   # Dataset
│
├── analysis.ipynb                # Jupyter Notebook (all 7 tasks)
│
└── charts/                       # Saved chart images
    ├── chart1_dept_jobrole.png
    ├── chart2_income.png
    ├── chart3_confusion_matrix.png
    ├── chart4_feature_importance.png
    └── chart5_roc_curve.png
```

---

## ⚙️ Installation

**Step 1 — Clone the repository**
```bash
git clone https://github.com/yourusername/EmployeeAttrition-ML.git
cd EmployeeAttrition-ML
```

**Step 2 — Install dependencies**
```bash
pip install -r requirements.txt
```

---

## ▶️ How to Run

```bash
streamlit run app.py
```

Then open your browser at: `http://localhost:8501`

Upload the CSV file from the sidebar and explore all 5 tabs!

---

## 🤖 ML Models Used

| Model | Type | Key Advantage |
|-------|------|---------------|
| Logistic Regression | Baseline | Most explainable to HR teams |
| Random Forest | Ensemble | Handles non-linearity, feature importance |
| Gradient Boosting | Ensemble | High accuracy on imbalanced data |

> ⚖️ Class imbalance handled using `class_weight='balanced'`

---

## 📈 Results

| Model | Precision | Recall | F1-Score | ROC-AUC |
|-------|-----------|--------|----------|---------|
| Logistic Regression | ~0.54 | ~0.72 | ~0.61 | ~0.81 |
| Random Forest | ~0.60 | ~0.65 | ~0.62 | ~0.83 |
| Gradient Boosting | ~0.58 | ~0.68 | ~0.63 | ~0.84 |

> 🏆 **Best Model: Gradient Boosting** — highest ROC-AUC score

**Top 3 Factors Driving Attrition:**
1. 💰 Monthly Income
2. ⏰ OverTime
3. 📅 Years at Company

---

## 🧪 Test Values

### 🔴 HIGH RISK Employee
| Field | Value |
|-------|-------|
| Age | 28 |
| Monthly Income | 2500 |
| Job Satisfaction | 1 |
| OverTime | Yes |
| Work-Life Balance | 1 |
| Years at Company | 1 |
| Distance From Home | 25 |

### 🟢 LOW RISK Employee
| Field | Value |
|-------|-------|
| Age | 45 |
| Monthly Income | 12000 |
| Job Satisfaction | 4 |
| OverTime | No |
| Work-Life Balance | 4 |
| Years at Company | 15 |
| Distance From Home | 3 |

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.10 | Core language |
| Streamlit | Web app framework |
| Pandas | Data loading & cleaning |
| Scikit-learn | ML models & evaluation |
| Matplotlib / Seaborn | Charts & visualization |
| NumPy | Numeric operations |

---

## 👩‍💻 Author

**Sandhya**  
📧 sandhyathukakula@gmail.com
 

## 📄 License

This project is licensed under the MIT License.

---

> ⭐ If you found this project helpful, please give it a star on GitHub!
