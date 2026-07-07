import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set style for premium visualizations
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12

# Harmonious premium color palette
PALETTE_MUTED = ["#4A90E2", "#E25A84"] # Blue/Pink
PALETTE_CATEGORICAL = ["#6A4C93", "#1A936F", "#F15BB5", "#EE4266", "#353535"]

def generate_plots(df, plots_dir):
    os.makedirs(plots_dir, exist_ok=True)
    
    # 1. Target Variable Distribution
    plt.figure()
    ax = sns.countplot(x='cardio', data=df, palette=PALETTE_MUTED)
    plt.title('Distribution of Cardiovascular Disease (Target Variable)')
    plt.xlabel('Cardiovascular Disease (0 = No, 1 = Yes)')
    plt.ylabel('Count')
    # Add counts on top of bars
    for p in ax.patches:
        ax.annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width() / 2., p.get_height() - 4000),
                    ha='center', va='center', color='white', fontweight='bold', xytext=(0, 0), textcoords='offset points')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'target_distribution.png'), dpi=300)
    plt.close()
    
    # 2. Correlation Matrix Heatmap
    plt.figure(figsize=(12, 10))
    # Drop id and original age (since we have age_years) for cleaner correlation
    corr_cols = [col for col in df.columns if col not in ['id', 'age']]
    corr = df[corr_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", cbar=True, square=True, linewidths=0.5)
    plt.title('Feature Correlation Matrix Heatmap')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'correlation_matrix.png'), dpi=300)
    plt.close()
    
    # 3. Blood Pressure Boxplots (Systolic and Diastolic)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    sns.boxplot(x='cardio', y='ap_hi', data=df, palette=PALETTE_MUTED, ax=axes[0], showfliers=False)
    axes[0].set_title('Systolic Blood Pressure (ap_hi) vs Cardio')
    axes[0].set_xlabel('Cardio')
    axes[0].set_ylabel('Systolic BP (mmHg)')
    
    sns.boxplot(x='cardio', y='ap_lo', data=df, palette=PALETTE_MUTED, ax=axes[1], showfliers=False)
    axes[1].set_title('Diastolic Blood Pressure (ap_lo) vs Cardio')
    axes[1].set_xlabel('Cardio')
    axes[1].set_ylabel('Diastolic BP (mmHg)')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'blood_pressure_boxplots.png'), dpi=300)
    plt.close()
    
    # 4. Age Distribution by Cardio Status
    plt.figure()
    sns.kdeplot(data=df, x='age_years', hue='cardio', fill=True, common_norm=False, palette=PALETTE_MUTED, alpha=0.5)
    plt.title('Age Distribution by Cardiovascular Disease Status')
    plt.xlabel('Age (Years)')
    plt.ylabel('Density')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'age_distribution.png'), dpi=300)
    plt.close()
    
    # 5. BMI Distribution by Cardio Status
    plt.figure()
    sns.boxplot(x='cardio', y='bmi', data=df, palette=PALETTE_MUTED, showfliers=False)
    plt.title('Body Mass Index (BMI) by Cardio Status')
    plt.xlabel('Cardio')
    plt.ylabel('BMI')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'bmi_boxplot.png'), dpi=300)
    plt.close()
    
    # 6. Lifestyle Risk Factors (Smoke, Alcohol, Active) vs Cardio
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Smoking vs Cardio
    sns.barplot(x='smoke', y='cardio', data=df, palette="crest", ax=axes[0], errorbar=None)
    axes[0].set_title('Cardio Prevalence by Smoking Status')
    axes[0].set_xlabel('Smoker (0 = No, 1 = Yes)')
    axes[0].set_ylabel('Prevalence Rate')
    axes[0].set_ylim(0, 1)
    
    # Alcohol vs Cardio
    sns.barplot(x='alco', y='cardio', data=df, palette="flare", ax=axes[1], errorbar=None)
    axes[1].set_title('Cardio Prevalence by Alcohol Intake')
    axes[1].set_xlabel('Alcohol Intake (0 = No, 1 = Yes)')
    axes[1].set_ylabel('Prevalence Rate')
    axes[1].set_ylim(0, 1)
    
    # Physical Activity vs Cardio
    sns.barplot(x='active', y='cardio', data=df, palette="viridis", ax=axes[2], errorbar=None)
    axes[2].set_title('Cardio Prevalence by Physical Activity')
    axes[2].set_xlabel('Active (0 = No, 1 = Yes)')
    axes[2].set_ylabel('Prevalence Rate')
    axes[2].set_ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'lifestyle_vs_cardio.png'), dpi=300)
    plt.close()
    
    print(f"All visualizations saved successfully in {plots_dir}")

def main():
    project_dir = r"C:\Users\Vaibhav\.gemini\antigravity\scratch\cardio_project"
    cleaned_csv = os.path.join(project_dir, "cardio_cleaned.csv")
    plots_dir = os.path.join(project_dir, "plots")
    
    if not os.path.exists(cleaned_csv):
        print(f"Cleaned dataset not found at {cleaned_csv}. Please run preprocess_cardio.py first.")
        return
        
    df = pd.read_csv(cleaned_csv)
    generate_plots(df, plots_dir)

if __name__ == "__main__":
    main()
