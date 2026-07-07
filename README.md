# Cardiovascular Disease Prediction - Major Project

This is my major project for the AI & ML course. The goal is to build a machine learning model that can predict whether a patient has cardiovascular disease based on clinical data and lifestyle features.

## 📊 About the Dataset
The dataset contains clinical records of 70,000 patients with the following features:
- **Age**: Given in days (I converted this to years for better analysis)
- **Gender**: 1 for female, 2 for male
- **Height**: In cm
- **Weight**: In kg
- **ap_hi**: Systolic blood pressure (mmHg)
- **ap_lo**: Diastolic blood pressure (mmHg)
- **Cholesterol**: 1 (normal), 2 (above normal), 3 (well above normal)
- **gluc**: Glucose levels (1: normal, 2: above normal, 3: well above normal)
- **smoke**: Smoking status (0: no, 1: yes)
- **alco**: Alcohol intake (0: no, 1: yes)
- **active**: Physical activity (0: no, 1: yes)
- **cardio**: Target variable (0: healthy, 1: has disease)

---

## 🛠️ Data Cleaning & Preprocessing
Before training the models, I cleaned the dataset to fix typos and remove unrealistic values (especially in the blood pressure columns):
1. **Age**: Converted days to years (`age / 365.25`).
2. **Blood Pressure**: Fixed typos where extra zeroes were added (e.g. `1200` became `120` and `800` became `80`). I also swapped cases where systolic and diastolic values were entered in the wrong order, and filtered out extreme, clinically impossible values.
3. **Outliers**: Dropped records with unrealistic heights (below 120cm or above 220cm) and weights (below 30kg or above 200kg).
4. **New Feature**: Added Body Mass Index (BMI) to help the model learn weight-to-height relationships better.
- **Data Saved**: Cleaned 70,000 rows down to 69,668 rows (kept **99.53%** of the data).

---

## 📈 Key Insights from Data Analysis (EDA)
I generated several plots to understand the data before modeling (saved in the `plots/` folder):
- `target_distribution.png`: Shows the target variable is balanced (almost a 50/50 split).
- `correlation_matrix.png`: Heatmap showing correlations. Systolic/diastolic blood pressure, age, and weight have the strongest positive correlation with heart disease.
- `blood_pressure_boxplots.png`: Shows that patients with cardiovascular disease have significantly higher blood pressure.
- `age_distribution.png`: Shows the disease risk increases sharply as patients get older, especially past age 50.
- `lifestyle_vs_cardio.png`: Visualizes how smoking, drinking, and physical activity relate to the disease. Physically active patients have a lower rate of heart disease.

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
- **Random Forest** got the highest overall accuracy (**73.86%**) and precision (**76.04%**). I saved this as my final model (`best_cardio_model.pkl`).
- **Decision Tree** had the highest recall (**73.14%**), which is useful since we want to minimize false negatives in medical predictions.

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
