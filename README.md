<div align="center">

# 🩺 Early Diabetes Detection AI

**A machine learning pipeline and interactive Streamlit web app for early diabetes risk screening using clinical and metabolic features.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/Boosting-XGBoost-0066CC?style=flat-square)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)

</div>

---

## 📌 Overview

Early identification of diabetes and pre-diabetic risk helps clinicians intervene sooner and reduce long-term metabolic and microvascular complications. This project builds a supervised machine learning workflow trained on clinical features including glucose, BMI, insulin, age, and family history, and pairs it with an interactive Streamlit dashboard for real time risk assessment and preset patient exploration.

![Early Diabetes Detection AI UI](preview.png)

---

## 📄 Project Report

For full details on data preprocessing, feature scaling, model evaluation, and clinical interpretation, see the project report included in this repository:

👉 **[Read the Project Report (`Diabetes_Report.pdf`)](./ML_Diabetes_Report.pdf)**


---

## 📊 Workflow & Model Highlights

* **Data Cleaning & Imputation:** Replaces biologically impossible zero values in clinical measurements (such as `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI`) with `NaN` and imputes missing entries using feature medians[cite: 20].
* **Feature Scaling:** Applies `StandardScaler` so features with different numerical ranges contribute fairly during model training and inference[cite: 20].
* **Multi-Model Benchmarking:** Compares **Logistic Regression**, **Random Forest**, and **XGBoost** using AUROC and accuracy metrics, exporting the trained model (`diabetes_model.pkl`) and scaler (`scaler.pkl`) for deployment[cite: 20].
* **Interactive Clinical Dashboard:** Features one-click patient presets (*Healthy Baseline*, *Borderline / Pre-Diabetic*, *High-Risk Profile*), sidebar sliders, color-coded vital cards, and risk probability feedback.

---

## 🩺 Clinical Features Analyzed

| Feature | Clinical Meaning | Reference Context |
| :--- | :--- | :--- |
| **Glucose** | Plasma glucose concentration | Fasting normal typically `70 – 99 mg/dL` |
| **BMI** | Body mass index (`kg/m²`) | Standard adult range `18.5 – 24.9` |
| **Blood Pressure** | Diastolic blood pressure (`mm Hg`) | Standard reference `< 80 mm Hg` |
| **Insulin** | Serum insulin level (`µU/mL`) | Evaluated alongside glucose & metabolic profile |
| **Age** | Patient age in years | Age is a key non-modifiable risk factor |
| **Diabetes Pedigree Function** | Hereditary / family history risk score | Captures familial predisposition |
| **Skin Thickness** | Triceps skin fold thickness (`mm`) | Subcutaneous fat indicator |
| **Pregnancies** | Number of pregnancies | Relevant to gestational/metabolic history |

---

## 🛠️ Tech Stack

| Category | Tools & Libraries |
| :--- | :--- |
| **Language** | Python 3 |
| **Machine Learning** | Scikit-Learn (Logistic Regression, Random Forest), XGBoost, Joblib[cite: 20] |
| **Data & Visualization** | Pandas, NumPy, Matplotlib, Seaborn[cite: 20] |
| **Web Interface** | Streamlit (Custom CSS)[cite: 20] |

---

## 📂 Repository Structure

```text
Early-Diabetes-Detection-ML/
├── app.py                  # Interactive Streamlit web application
├── model_training.py       # Preprocessing, model benchmarking & artifact export
├── requirements.txt        # Project dependencies
├── preview.png             # Streamlit UI screenshot
├── Diabetes_Report.pdf     # Project report
└── README.md               # Project documentation
```

---

## 🚀 Getting Started

1. **Clone the repository**
   ```bash
   git clone [https://github.com/YOUR-USERNAME/Early-Diabetes-Detection-ML.git](https://github.com/YOUR-USERNAME/Early-Diabetes-Detection-ML.git)
   cd Early-Diabetes-Detection-ML
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Train the model** *(generates `diabetes_model.pkl` and `scaler.pkl`)*
   ```bash
   python model_training.py
   ```

4. **Launch the Streamlit app**
   ```bash
   streamlit run app.py
   ```

---

## 👩‍🔬 Author

**Meghna Jagadeep**  
B.Tech Biotechnology — Vellore Institute of Technology (VIT), Vellore  
📫 [Email](mailto:meghnajag24@gmail.com) • [GitHub](https://github.com/megh-j)
