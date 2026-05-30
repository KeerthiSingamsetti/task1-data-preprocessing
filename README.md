# task1-data-preprocessing
Task 1 of AI &amp; ML Internship - Data Cleaning and Preprocessing using Pandas, NumPy, and Seaborn on the Titanic dataset.

# Task 1 - Data Cleaning & Preprocessing

##  Objective
Clean and prepare raw data for Machine Learning using the Titanic dataset.

## Tools Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Project Structure

task1-data-preprocessing/
├── titanic.csv              
├── titanic_final.csv        
├── preprocessing.py         
├── outliers_boxplot.png     
└── README.md                

## Steps Performed

### Step 1 - Explore Dataset
- Loaded the Titanic dataset
- Checked shape, data types, missing values and basic statistics

### Step 2 - Handle Missing Values
- Dropped Cabin column (77% missing)
- Filled Age with median value
- Filled Embarked with most frequent value

### Step 3 - Encoding Categorical Features
- Label Encoded Sex column (male=0, female=1)
- One-Hot Encoded Embarked column (S, C, Q)

### Step 4 - Feature Scaling
- Applied StandardScaler on Age and Fare columns
- Brings all numerical features to the same scale

### Step 5 - Outlier Detection and Removal
- Visualized outliers using Boxplots
- Removed outliers using IQR method on Age and Fare

##  Dataset
- Source: Titanic Dataset
- Rows: 891
- Columns: 12

##  Output
- Clean preprocessed dataset saved as titanic_final.csv
- Outlier boxplot saved as outliers_boxplot.png
