# 🏥 Healthcare Fraud Detection System

A machine learning project that builds an **XGBoost classification model** to detect fraudulent healthcare providers using historical claims data.

## 📋 Project Overview

This project analyzes healthcare claims data to identify providers with potential fraudulent activity using XGBoost, a gradient boosting algorithm. The model is trained on beneficiary, inpatient, and outpatient claim datasets, with engineered features at the provider level.

## 🎯 Key Features

- **Data Integration**: Merges beneficiary, inpatient, outpatient, and provider datasets
- **Feature Engineering**: Creates provider-level aggregated features (total claims, average/max claim amounts, unique patients)
- **Class Imbalance Handling**: Uses SMOTE to balance the imbalanced fraud/non-fraud dataset
- **XGBoost Model**: 300 estimators, trained on resampled data with 80-20 train-test split
- **Model Evaluation**: Classification report, ROC-AUC score (~0.91), confusion matrix analysis
- **Visualizations**: Feature importance plots, fraud distribution, claim amount analysis, confusion matrix heatmap
- **Model Serialization**: Saves trained model as `fraud_model.pkl`

## 📊 Workflow

1. **Data Loading**: Load 4 CSV datasets from the `Datasets/` folder
2. **Data Preprocessing**: Combine claims, merge with beneficiary and provider data, handle missing values
3. **Feature Engineering**: Create provider-level aggregated metrics
4. **Train-Test Split**: 80-20 split with stratification
5. **Handle Imbalance**: Apply SMOTE on training data
6. **Model Training**: Train XGBoost classifier
7. **Evaluation**: Generate classification metrics and visualizations
8. **Model Export**: Save trained model for deployment

## 📁 Project Structure

```
d:\Digitivity/
├── healthcare-fraud-detection.ipynb           # Main Jupyter notebook
├── fraud_model.pkl              # Trained XGBoost model (output)
├── README.md                    # This file
│
└── Datasets/
    ├── Train_Beneficiarydata-1542865627584.csv
    ├── Train_Inpatientdata-1542865627584.csv
    ├── Train_Outpatientdata-1542865627584.csv
    ├── Train-1542865627584.csv
    ├── Test_Beneficiarydata-1542969243754.csv
    ├── Test_Inpatientdata-1542969243754.csv
    ├── Test_Outpatientdata-1542969243754.csv
    └── Test-1542969243754.csv
```

## 🚀 Running the Notebook

### Prerequisites

Install required Python packages:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost joblib
```

### Steps

1. Open `healthcare-fraud-detection.ipynb` in Jupyter or VS Code
2. Run cells sequentially from top to bottom
3. The notebook will generate:
   - Data visualizations
   - Model evaluation metrics
   - `fraud_model.pkl` (trained model)

## 📊 Notebook Sections

### 1. **Data Loading**
Loads 4 CSV datasets:
- Beneficiary data (patient information)
- Inpatient claims
- Outpatient claims  
- Provider data with fraud labels

### 2. **Data Preprocessing**
- Combines inpatient and outpatient claims
- Merges with beneficiary and provider data
- Handles missing values (>50% dropped, rest filled by median/mode)
- Converts date columns to datetime format

### 3. **Feature Engineering**
Creates provider-level aggregate features:
- **TotalClaims** - Number of claims per provider
- **AvgClaimAmt** - Average claim amount
- **MaxClaimAmt** - Maximum claim amount
- **UniquePatients** - Number of unique patients served

### 4. **Model Training**
- **Train-Test Split**: 80-20 split
- **Class Imbalance Handling**: SMOTE (Synthetic Minority Over-sampling Technique) on training data only
- **XGBoost Configuration**:
  - 300 estimators
  - Max depth: 6
  - Learning rate: 0.05
  - Scale pos weight: 5 (for imbalanced data)

### 5. **Model Evaluation**
- Classification report (precision, recall, F1-score)
- ROC-AUC score (~0.91)
- Confusion matrix analysis

### 6. **Visualizations**
- Confusion matrix heatmap
- Fraud vs non-fraud distribution
- Feature importance bar chart
- Average claim amount distribution
- Fraud vs claim amount boxplot

### 7. **Model Export**
Saves trained model as `fraud_model.pkl` using joblib

## 📈 Model Performance

The XGBoost model achieves:
- **ROC-AUC Score**: ~0.91 (strong discrimination between fraud/non-fraud)
- **Balanced Performance**: Handles imbalanced dataset effectively with SMOTE
- **Feature-Driven**: Learns patterns from provider-level behavior metrics

## 🔧 Important Notes

1. **Data Dependency**: Ensure all CSV files are in the `Datasets/` folder before running
2. **SMOTE Application**: SMOTE is applied only to training data to prevent data leakage
3. **Random State**: Set to 42 for reproducibility
4. **Missing Values**: Columns with >50% missing data are dropped
5. **Date Features**: Claim duration is calculated as the difference between start and end dates

## 🎯 Key Insights

- **Class Imbalance**: The dataset has significantly fewer fraud cases (requiring SMOTE)
- **Feature Importance**: Provider claim patterns are strong indicators of fraud
- **Claim Amount**: Both high maximum and high average claims correlate with fraud risk
- **Patient Volume**: Legitimate providers tend to serve more unique patients

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| pandas | Data manipulation and analysis |
| numpy | Numerical computing |
| matplotlib | Data visualization |
| seaborn | Statistical data visualization |
| scikit-learn | Machine learning tools (metrics, preprocessing) |
| imbalanced-learn | SMOTE for handling imbalanced data |
| xgboost | XGBoost classifier |
| joblib | Model serialization |

## 👤 Author Notes

This project demonstrates a complete end-to-end machine learning workflow:
- Data loading and exploration
- Data cleaning and preprocessing
- Feature engineering
- Model training with imbalanced data handling
- Comprehensive model evaluation
- Model persistence for production use
