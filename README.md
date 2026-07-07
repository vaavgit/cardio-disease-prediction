# Cardiovascular Disease Prediction - Major Project

This is my major project for the AI & ML course. The goal is to build and train machine learning models that can predict whether a patient has cardiovascular disease based on clinical data and lifestyle features.

## 📊 Project Overview
Cardiovascular disease is one of the leading causes of death globally. In this project, I performed data cleaning, exploratory data analysis, and feature engineering, and then implemented, compared, and evaluated five classification models.

---

## 🛠️ Data Cleaning & Preprocessing
Before training any models, I cleaned the dataset to fix typos and remove unrealistic values (especially in the blood pressure columns):
1. **Age**: Converted days to years (`age / 365.25`).
2. **Blood Pressure**: Corrected typos (e.g. dividing by 10 for trailing zeroes like `1200` to `120`). Swapped reversed blood pressures (`ap_lo` > `ap_hi`). Filtered systolic BP to $[80, 220]$ and diastolic BP to $[40, 130]$.
3. **Outliers**: Filtered out extreme height outliers (< 120cm or > 220cm) and weight outliers (< 30kg or > 200kg).
4. **New Feature**: Added Body Mass Index (BMI) to help the model learn weight-to-height relationships better.
- **Results**: Preserved **99.53%** of the original rows (69,668 rows remaining), ensuring a very high quality dataset.

---

## 📈 Key Insights from Data Analysis (EDA)
I generated several exploratory plots (saved in the `plots/` folder):
- `target_distribution.png`: Shows that target classes are fully balanced.
- `correlation_matrix.png`: Heatmap showing positive correlation of disease with Blood Pressure, Age, and Weight.
- `blood_pressure_boxplots.png`: Clearly demonstrates higher BP in diseased patients.
- `age_distribution.png`: Shows the disease risk increases sharply as patients get older, especially past age 50.
- `lifestyle_vs_cardio.png`: Visualizes how smoking, drinking, and physical activity relate to the disease. Active patients show a lower prevalence of cardiovascular disease.

---

## 🤖 Models Trained & Results
I split the clean data into an 80/20 train/test split. I scaled the numerical features using `StandardScaler` and trained five different classification models. Since SVM takes a very long time to run on 55k rows, I trained it on a representative sample of 15,000 training records.

Here are the test results for each model:

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest** | **73.86%** | **76.04%** | **69.60%** | **72.68%** |
| **Support Vector Machine (SVM)** | **73.34%** | **75.30%** | **69.40%** | **72.23%** |
| **Decision Tree** | **73.09%** | **73.03%** | **73.14%** | **73.08%** |
| **Logistic Regression** | **72.98%** | **75.44%** | **68.08%** | **71.57%** |
| **K-Nearest Neighbors (KNN)** | **71.39%** | **72.00%** | **69.93%** | **70.95%** |

### **Observations**:
- **Random Forest** achieved the highest overall accuracy of **73.86%** and the highest precision of **76.04%**. I saved this as my final model (`best_cardio_model.pkl`).
- **Decision Tree** had the highest recall (**73.14%**), which is useful in medical diagnosis where minimizing false negatives is vital.

---

## 📁 Project Structure
```text
cardio-disease-prediction/
├── preprocess_cardio.py     # Data cleaning, outlier removal, and scaling
├── visualize_cardio.py      # EDA and visualization plots
├── train_cardio.py          # Model training, evaluation, and comparison
├── requirements.txt         # Dependencies
├── README.md                # This file
├── LICENSE                  # MIT License
├── best_cardio_model.pkl    # Serialized best model (Random Forest)
├── cardio_scaler.pkl        # Serialized feature scaler
└── plots/                   # Saved visualization and performance plots
```

---

## 🚀 How to Run
1. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```
2. Put `cardio_train.csv` in the same directory.
3. Run preprocessing:
   ```bash
   python preprocess_cardio.py
   ```
4. Run plots:
   ```bash
   python visualize_cardio.py
   ```
5. Train and compare models:
   ```bash
   python train_cardio.py
   ```

---

## 📄 License
This project is open-source under the **MIT License**. See [LICENSE](LICENSE) for details.
