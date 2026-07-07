# Cardiovascular Disease Prediction

This repository contains the code, analysis, and models for predicting the presence or absence of cardiovascular disease in patients based on clinical and lifestyle features. This is the Major Project for the AI & ML Course.

## 🏥 Dataset Overview
The dataset contains 70,000 patient records with 11 features:
- **Age**: Objective, in days (converted to years for analysis)
- **Gender**: Categorical (1: female, 2: male)
- **Height**: Objective, in cm
- **Weight**: Objective, in kg
- **Systolic BP (`ap_hi`)**: Examination, mmHg
- **Diastolic BP (`ap_lo`)**: Examination, mmHg
- **Cholesterol**: Examination (1: normal, 2: above normal, 3: well above normal)
- **Glucose (`gluc`)**: Examination (1: normal, 2: above normal, 3: well above normal)
- **Smoking (`smoke`)**: Subjective, binary (0: no, 1: yes)
- **Alcohol intake (`alco`)**: Subjective, binary (0: no, 1: yes)
- **Physical activity (`active`)**: Subjective, binary (0: no, 1: yes)
- **Cardiovascular Disease (`cardio`)**: Target variable, binary (0: healthy, 1: has disease)

---

## 🛠️ Preprocessing and Data Cleaning
Before training the models, the data was cleaned in `preprocess_cardio.py` using clinical boundaries to handle outliers and measurement typos:
1. **Age Conversion**: Converted age from days to years.
2. **BP Outlier Clean**: Corrected typos (e.g. dividing by 10 for trailing zeroes like `1200` to `120`). Swapped reversed blood pressure values (`ap_lo` > `ap_hi`). Filtered systolic BP to $[80, 220]$ and diastolic BP to $[40, 130]$.
3. **Physical Dimensions**: Dropped extreme height outliers (< 120cm or > 220cm) and weight outliers (< 30kg or > 200kg).
4. **New Feature**: Calculated Body Mass Index (BMI) using weight and height.
- **Result**: Preserved **99.53%** of the original rows (69,668 rows remaining), ensuring a very high quality dataset.

---

## 📊 Exploratory Data Analysis & Visualizations
Exploratory visualizations were generated using `visualize_cardio.py` and saved to the `plots/` folder:
- `target_distribution.png`: Shows that the classes (cardio vs healthy) are perfectly balanced (~50% each).
- `correlation_matrix.png`: Heatmap showing correlations. Blood pressure (`ap_hi`, `ap_lo`), `age_years`, and `bmi`/`weight` are the strongest positive correlates with cardiovascular disease.
- `blood_pressure_boxplots.png`: Patients with cardiovascular disease have significantly higher median systolic and diastolic blood pressure.
- `age_distribution.png`: Risk increases dramatically with age; the density peaks around 50–60 years for cardio-positive patients.
- `lifestyle_vs_cardio.png`: Compares prevalence rates across lifestyle factors (smoking, alcohol, activity). Active patients show a lower prevalence of cardiovascular disease.

---

## 🤖 Models & Evaluation
We trained and compared 5 classification algorithms in `train_cardio.py`. Since SVM is computationally heavy, it was trained on a representative sample of 15,000 records. All models were evaluated on the same test set (20% of the data):

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest** | **73.86%** | **76.04%** | **69.60%** | **72.68%** |
| **Support Vector Machine** | **73.34%** | **75.30%** | **69.40%** | **72.23%** |
| **Decision Tree** | **73.09%** | **73.03%** | **73.14%** | **73.08%** |
| **Logistic Regression** | **72.98%** | **75.44%** | **68.08%** | **71.57%** |
| **K-Nearest Neighbors** | **71.39%** | **72.00%** | **69.93%** | **70.95%** |

### **Key Insights**:
- **Random Forest** achieved the highest overall accuracy of **73.86%** and the highest precision of **76.04%**.
- **Decision Tree** provided the highest recall (**73.14%**), which is useful in medical diagnosis where minimizing false negatives is vital.
- The best performing model (Random Forest) was serialized to `best_cardio_model.pkl`.

---

## 🚀 How to Run the Scripts
1. Activate your virtual environment and install the requirements:
   ```bash
   pip install -r requirements.txt
   ```
2. Place the dataset `cardio_train.csv` inside this folder.
3. Run preprocessing:
   ```bash
   python preprocess_cardio.py
   ```
4. Generate visualizations:
   ```bash
   python visualize_cardio.py
   ```
5. Train models and output comparison:
   ```bash
   python train_cardio.py
   ```
