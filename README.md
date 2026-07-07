# Cardio Disease Prediction 🏥💓

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Jupyter Notebook](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)](https://jupyter.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-green.svg)](https://scikit-learn.org/)

> **An AI/ML course project that predicts cardiovascular disease risk using machine learning classification models.**

This project implements multiple machine learning algorithms to predict cardiovascular disease based on patient health metrics and lifestyle factors. Includes data preprocessing, exploratory analysis, model training, and performance evaluation.

---

## 📊 Project Overview

Cardiovascular disease is one of the leading causes of death globally. This project develops predictive models that can help identify at-risk patients based on their health data.

### Key Objectives
- ✅ Analyze cardiovascular disease datasets
- ✅ Perform data cleaning and feature engineering
- ✅ Build and train multiple classification models
- ✅ Evaluate and compare model performance
- ✅ Achieve high accuracy and recall metrics

---

## 📈 Features

### Data Analysis
- **Dataset Size**: Comprehensive patient health records
- **Features**: Age, gender, blood pressure, cholesterol, glucose, etc.
- **Target Variable**: Cardiovascular disease presence (binary classification)
- **Exploratory Analysis**: Statistical summaries and visualizations

### Machine Learning Models
- **Logistic Regression** - Baseline model
- **Decision Tree** - Tree-based classification
- **Random Forest** - Ensemble method
- **Support Vector Machine (SVM)** - Kernel-based classifier
- **Gradient Boosting** - Advanced ensemble technique
- **Neural Networks** - Deep learning approach

### Evaluation Metrics
- Accuracy
- Precision & Recall
- F1-Score
- ROC-AUC Score
- Confusion Matrix

---

## 🔧 Tech Stack

- **Language**: Python 3.8+
- **Notebook**: Jupyter Notebook
- **Libraries**:
  - `scikit-learn` - Machine learning models
  - `pandas` - Data manipulation
  - `numpy` - Numerical computations
  - `matplotlib` - Data visualization
  - `seaborn` - Statistical graphics
  - `tensorflow/keras` - Deep learning (optional)

---

## 📦 Installation

### 1. Clone Repository
```bash
git clone https://github.com/vaavgit/cardio-disease-prediction.git
cd cardio-disease-prediction
```

### 2. Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Launch Jupyter Notebook
```bash
jupyter notebook
```

Then open the notebook file to run the analysis.

---

## 🎯 Usage

1. **Data Loading** - Load the cardiovascular disease dataset
2. **Exploratory Analysis** - Visualize data distributions and relationships
3. **Data Preprocessing** - Clean, normalize, and split data
4. **Model Training** - Train multiple classification models
5. **Model Evaluation** - Compare performance metrics
6. **Predictions** - Make predictions on new patient data

---

## 📋 Dataset Description

### Features
| Feature | Description | Type |
|---------|-------------|------|
| Age | Patient age in years | Numeric |
| Gender | Patient gender | Categorical |
| Blood Pressure | Systolic/Diastolic BP | Numeric |
| Cholesterol | Cholesterol levels | Numeric |
| Glucose | Blood glucose levels | Numeric |
| Smoking | Smoking status | Boolean |
| Alcohol | Alcohol consumption | Boolean |
| Physical Activity | Exercise frequency | Numeric |

### Target Variable
- **Cardio Disease** (0 = No disease, 1 = Disease present)

---

## 📊 Results & Performance

The project evaluates multiple models and reports:
- Best-performing model
- Accuracy, Precision, Recall metrics
- ROC-AUC curves
- Feature importance analysis
- Cross-validation scores

---

## 🎓 Learning Outcomes

This project demonstrates:
- Data preprocessing and cleaning techniques
- Feature engineering and selection
- Model selection and hyperparameter tuning
- Cross-validation and regularization
- Performance metrics and model evaluation
- Handling imbalanced datasets
- Overfitting prevention strategies

---

## 📁 Project Structure

```
cardio-disease-prediction/
├── cardio_disease_prediction.ipynb  # Main analysis notebook
├── requirements.txt                  # Python dependencies
├── data/                             # Dataset directory
│   └── cardio_data.csv              # Source data
├── README.md                         # This file
└── LICENSE                           # MIT License
```

---

## 💡 Key Insights

- Identify most important features for disease prediction
- Analyze age and gender correlations with cardiovascular disease
- Compare model performance for production deployment
- Understand trade-offs between precision and recall

---

## 📈 Model Comparison

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Logistic Regression | - | - | - | - |
| Decision Tree | - | - | - | - |
| Random Forest | - | - | - | - |
| SVM | - | - | - | - |
| Gradient Boosting | - | - | - | - |

*Run notebook to populate results*

---

## 🚀 Future Improvements

- [ ] Hyperparameter tuning with GridSearchCV
- [ ] Feature selection optimization
- [ ] Handling class imbalance (SMOTE)
- [ ] Ensemble stacking
- [ ] Real-time prediction API
- [ ] Model deployment with Flask/FastAPI
- [ ] SHAP values for model explainability
- [ ] Production-ready pipeline

---

## 📚 References

- [scikit-learn Documentation](https://scikit-learn.org/)
- [Kaggle Cardiovascular Datasets](https://www.kaggle.com/datasets)
- [Machine Learning Best Practices](https://developers.google.com/machine-learning)

---

## 📄 License

This project is licensed under the **MIT License** - see [LICENSE](LICENSE) file for details.

---

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Open a Pull Request

---

## 📧 Contact

For questions or feedback, feel free to open an issue on GitHub.

**Made with ❤️ by [@vaavgit](https://github.com/vaavgit)**

⭐ If you found this helpful, please star the repository!
