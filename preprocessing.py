import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

# ================================
# STEP 1 - EXPLORE
# ================================
def step1_explore(df):
    print("="*50)
    print("STEP 1 - EXPLORING DATASET")
    print("="*50)

    # Show first 5 rows
    print("\nFirst 5 rows:")
    print(df.head())

    # Show shape
    print("\nShape (rows, columns):")
    print(df.shape)

    # Show data types
    print("\nData Types:")
    print(df.dtypes)

    # Show missing values
    print("\nMissing Values:")
    print(df.isnull().sum())

    # Show basic statistics
    print("\nBasic Statistics:")
    print(df.describe())

    return df

# ================================
# STEP 2 - HANDLE MISSING VALUES
# ================================
def step2_clean(df):
    print("\n" + "="*50)
    print("STEP 2 - HANDLING MISSING VALUES")
    print("="*50)

    # Drop Cabin (77% missing)
    df = df.drop(columns=['Cabin'])

    # Fill Age with median (stable than mean)
    df['Age'] = df['Age'].fillna(df['Age'].median())

    # Fill Embarked with most frequent value
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

    # Confirm no missing values
    print("Missing values after cleaning:")
    print(df.isnull().sum())
    print("✅ Cleaning done!")

    return df

# ================================
# STEP 3 - ENCODING
# ================================
def step3_encode(df):
    print("\n" + "="*50)
    print("STEP 3 - ENCODING CATEGORICAL FEATURES")
    print("="*50)

    # Label encode Sex (male=0, female=1)
    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
    print("Label Encoded Sex:")
    print(df['Sex'].value_counts())

    # One-hot encode Embarked
    df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)
    print("\nOne-Hot Encoded Embarked")

    # Show all columns after encoding
    print("\nColumns after encoding:")
    print(df.columns.tolist())
    print("✅ Encoding done!")

    return df

# ================================
# STEP 4 - SCALING
# ================================
def step4_scale(df):
    print("\n" + "="*50)
    print("STEP 4 - SCALING NUMERICAL FEATURES")
    print("="*50)

    # Standardize Age and Fare using StandardScaler
    scaler = StandardScaler()
    df[['Age', 'Fare']] = scaler.fit_transform(df[['Age', 'Fare']])

    # Show scaled values
    print("After scaling Age and Fare:")
    print(df[['Age', 'Fare']].head())
    print("✅ Scaling done!")

    return df

# ================================
# STEP 5 - OUTLIERS
# ================================
def step5_outliers(df):
    print("\n" + "="*50)
    print("STEP 5 - DETECTING & REMOVING OUTLIERS")
    print("="*50)

    # Plot boxplots to visualize outliers
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    sns.boxplot(y=df['Age'])
    plt.title('Age Outliers')
    plt.subplot(1, 2, 2)
    sns.boxplot(y=df['Fare'])
    plt.title('Fare Outliers')
    plt.tight_layout()
    plt.savefig('outliers_boxplot.png')
    print("Boxplot saved as outliers_boxplot.png")

    # Remove outliers using IQR method
    print("\nShape before removing outliers:", df.shape)
    for col in ['Age', 'Fare']:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        df = df[(df[col] >= Q1 - 1.5*IQR) & (df[col] <= Q3 + 1.5*IQR)]

    print("Shape after removing outliers:", df.shape)
    print("✅ Outliers removed!")

    return df

# ================================
# MAIN
# ================================
def main():
    print("🚀 STARTING DATA PREPROCESSING PIPELINE")
    print("="*50)

    # Load dataset
    df = pd.read_csv('titanic.csv')
    print("Dataset loaded!")

    # Run all steps
    df = step1_explore(df)
    df = step2_clean(df)
    df = step3_encode(df)
    df = step4_scale(df)
    df = step5_outliers(df)

    # Save final cleaned data
    df.to_csv('titanic_final.csv', index=False)

    print("\n" + "="*50)
    print("✅ ALL STEPS DONE!")
    print("Final data saved to titanic_final.csv")
    print("Boxplot saved as outliers_boxplot.png")
    print("="*50)

main()