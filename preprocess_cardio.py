import os
import pandas as pd
import numpy as np

def clean_data(df):
    initial_shape = df.shape[0]
    print(f"Initial dataset size: {initial_shape} rows")
    
    # 1. Convert age in days to years
    df['age_years'] = df['age'] / 365.25
    
    # Cast blood pressure columns to float to allow division
    df['ap_hi'] = df['ap_hi'].astype(float)
    df['ap_lo'] = df['ap_lo'].astype(float)
    
    # 2. Clean negative BP values
    df['ap_hi'] = df['ap_hi'].abs()
    df['ap_lo'] = df['ap_lo'].abs()
    
    # 3. Clean trailing zeroes typos (e.g. 1200 -> 120, 800 -> 80)
    # Systolic typos
    df.loc[(df['ap_hi'] >= 700) & (df['ap_hi'] < 3000), 'ap_hi'] /= 10
    df.loc[df['ap_hi'] >= 7000, 'ap_hi'] /= 100
    
    # Diastolic typos
    df.loc[(df['ap_lo'] >= 400) & (df['ap_lo'] < 2000), 'ap_lo'] /= 10
    df.loc[df['ap_lo'] >= 4000, 'ap_lo'] /= 100
    
    # 4. Swap systolic and diastolic if they are reversed
    reversed_bp = df['ap_lo'] > df['ap_hi']
    if reversed_bp.any():
        print(f"Swapping reversed BP for {reversed_bp.sum()} records...")
        temp = df.loc[reversed_bp, 'ap_hi'].copy()
        df.loc[reversed_bp, 'ap_hi'] = df.loc[reversed_bp, 'ap_lo']
        df.loc[reversed_bp, 'ap_lo'] = temp
        
    # 5. Filter blood pressure to clinical bounds
    # Systolic should be between 80 and 220 mmHg
    # Diastolic should be between 40 and 130 mmHg
    df = df[(df['ap_hi'] >= 80) & (df['ap_hi'] <= 220)]
    df = df[(df['ap_lo'] >= 40) & (df['ap_lo'] <= 130)]
    
    # 6. Clean height and weight outliers
    # Height between 120 cm and 220 cm
    # Weight between 30 kg and 200 kg
    df = df[(df['height'] >= 120) & (df['height'] <= 220)]
    df = df[(df['weight'] >= 30) & (df['weight'] <= 200)]
    
    # 7. Add BMI (Body Mass Index) feature
    df['bmi'] = df['weight'] / ((df['height'] / 100) ** 2)
    
    final_shape = df.shape[0]
    print(f"Cleaned dataset size: {final_shape} rows")
    print(f"Kept {final_shape / initial_shape * 100:.2f}% of the original data.")
    
    return df

def main():
    project_dir = r"C:\Users\Vaibhav\.gemini\antigravity\scratch\cardio_project"
    csv_path = os.path.join(project_dir, "cardio_train.csv")
    cleaned_path = os.path.join(project_dir, "cardio_cleaned.csv")
    
    # Load dataset
    df = pd.read_csv(csv_path, sep=';')
    
    # Clean data
    df_cleaned = clean_data(df)
    
    # Save cleaned data
    df_cleaned.to_csv(cleaned_path, index=False)
    print(f"Saved cleaned dataset to {cleaned_path}")

if __name__ == "__main__":
    main()
