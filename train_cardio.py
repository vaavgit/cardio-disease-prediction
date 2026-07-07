import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib

def main():
    project_dir = r"C:\Users\Vaibhav\.gemini\antigravity\scratch\cardio_project"
    cleaned_csv = os.path.join(project_dir, "cardio_cleaned.csv")
    plots_dir = os.path.join(project_dir, "plots")
    
    if not os.path.exists(cleaned_csv):
        print(f"Cleaned dataset not found. Please run preprocess_cardio.py first.")
        return
        
    df = pd.read_csv(cleaned_csv)
    
    # 1. Separate Features and Target
    # Dropping 'id' and 'age' (using age_years instead)
    X = df.drop(columns=['id', 'age', 'cardio'])
    y = df['cardio']
    
    # 2. Train-Test Split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 3. Feature Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save the scaler for inference/walkthrough
    joblib.dump(scaler, os.path.join(project_dir, 'cardio_scaler.pkl'))
    
    # Define models
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=9),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42),
        "Support Vector Machine": SVC(kernel='rbf', C=1.0, random_state=42)
    }
    
    results = {}
    
    # Train and evaluate each model
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        # SVM is computationally expensive on 55,000 samples. 
        # To avoid hanging/timeouts, we train SVM on a representative subset of 15,000 samples.
        if name == "Support Vector Machine":
            print("Note: Training SVM on a representative subset of 15,000 samples for performance...")
            subset_idx = np.random.choice(X_train_scaled.shape[0], size=15000, replace=False)
            X_tr = X_train_scaled[subset_idx]
            y_tr = y_train.iloc[subset_idx]
        else:
            X_tr = X_train_scaled
            y_tr = y_train
            
        model.fit(X_tr, y_tr)
        
        # Predict on full test set
        y_pred = model.predict(X_test_scaled)
        
        # Calculate metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        results[name] = {
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-Score": f1,
            "Model_Object": model
        }
        
        print(f"{name} Results:")
        print(f"  Accuracy:  {acc:.4f}")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall:    {rec:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        
    # 4. Print Comparison Table
    results_df = pd.DataFrame(results).T.drop(columns=['Model_Object'])
    print("\nModel Comparison Table:")
    print(results_df)
    
    # Save comparison to CSV
    results_df.to_csv(os.path.join(project_dir, "model_comparison_metrics.csv"))
    
    # 5. Visual Comparison of Accuracy
    plt.figure(figsize=(10, 6))
    acc_series = results_df['Accuracy'].sort_values(ascending=False)
    # Generate custom colors from a premium palette
    colors = ["#4A90E2" if i == 0 else "#6A4C93" for i in range(len(acc_series))]
    ax = sns.barplot(x=acc_series.values, y=acc_series.index, hue=acc_series.index, palette=colors, legend=False)
    plt.title('Accuracy Comparison of ML Models (Cardiovascular Disease Prediction)')
    plt.xlabel('Accuracy')
    plt.ylabel('Model')
    plt.xlim(0.65, 0.75)  # Zoom in to highlight differences
    
    # Add values on the bars
    for p in ax.patches:
        width = p.get_width()
        ax.annotate(f'{width*100:.2f}%', (width, p.get_y() + p.get_height() / 2.),
                    ha='left', va='center', xytext=(5, 0), textcoords='offset points', fontweight='bold')
                    
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'model_accuracy_comparison.png'), dpi=300)
    plt.close()
    
    # 6. Save the Best Model
    best_model_name = results_df['Accuracy'].idxmax()
    best_model = results[best_model_name]['Model_Object']
    best_model_path = os.path.join(project_dir, 'best_cardio_model.pkl')
    joblib.dump(best_model, best_model_path)
    print(f"\nSaved the best model ({best_model_name}) to {best_model_path}")

if __name__ == "__main__":
    main()
