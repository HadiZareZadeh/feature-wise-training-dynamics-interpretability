# Feature-Wise Training Dynamics and Interpretability in Linear Models

## Project Description

This project investigates how individual features contribute to training dynamics in linear models. We analyze feature-wise optimization and feature interactions during training to gain insights into model interpretability and training behavior. By studying features in isolation and in combination, we develop a deeper understanding of how models learn and which features matter most.

**Why This Project Matters**:
- **Interpretability**: Understanding feature contributions is crucial for model interpretability
- **Feature Importance**: Reveals which features are most influential during training
- **Training Dynamics**: Shows how different features contribute to optimization
- **Feature Interactions**: Explores how features interact during the learning process
- **Model Understanding**: Provides insights into how linear models actually work

**Key Research Questions**:
- How much does each feature individually influence training?
- How do features interact during optimization?
- What can feature-wise training dynamics tell us about model interpretability?
- Which features contribute most to loss reduction?
- How do feature interactions affect the optimization process?

## Dataset Description

**Dataset Name**: UCI Adult Income Dataset (also known as Census Income Dataset)

**Source**: UCI Machine Learning Repository (https://archive.ics.uci.edu/ml/datasets/adult)

**Dataset Details**:
- **Number of samples**: ~32,561 (after removing missing values)
- **Number of features**: 14 features
  - **Numerical features (6)**: age, fnlwgt, education-num, capital-gain, capital-loss, hours-per-week
  - **Categorical features (8)**: workclass, education, marital-status, occupation, relationship, race, sex, native-country
- **Target variable**: income (binary classification)
  - <=50K: Low income
  - >50K: High income
- **Task**: Binary classification (predicting income level)
- **Missing values**: Some features contain '?' which are treated as missing and removed during preprocessing

**Why This Dataset**:
- **Multiple features**: Mix of numerical and categorical features provides diverse feature types to analyze
- **Interpretable**: Features have clear real-world meaning, making feature-wise analysis meaningful
- **Classification task**: Binary classification allows clear analysis of feature contributions
- **Feature interactions**: Natural feature relationships (e.g., education and occupation) create interesting interaction patterns to study
- **Feature diversity**: Different feature types (continuous, discrete, categorical) allow for comprehensive dynamics analysis
- **Well-known benchmark**: Standard dataset ensures results are comparable and reproducible

**Data Loading**:
```python
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
columns = ['age', 'workclass', 'fnlwgt', 'education', 'education-num', 
           'marital-status', 'occupation', 'relationship', 'race', 'sex',
           'capital-gain', 'capital-loss', 'hours-per-week', 'native-country', 'income']
df = pd.read_csv(url, names=columns, na_values=' ?', skipinitialspace=True)
df = df.dropna()
# Preprocessing: encode categorical features, standardize numerical features
```

**IMPORTANT**: No synthetic or hard-coded data is used in this project. All experiments use the real UCI Adult Income dataset loaded directly from the UCI repository or OpenML as a fallback.


## Project Structure

```
project8_feature_wise_dynamics/
├── README.md
├── requirements.txt
└── notebooks/
    ├── 01_single_feature_optimization.ipynb
    ├── 02_feature_interaction_analysis.ipynb
    └── 03_comparison_with_full_training.ipynb
```

## Key Experiments

### Experiment A: One-Feature-at-a-Time Training
- Freeze all model weights except one
- Optimize only that feature weight
- Measure loss reduction
- Repeat for each feature

### Experiment B: Feature Interaction Analysis
- Track weight updates during training
- Measure correlations between feature weight changes
- Observe interaction effects on the target

## Learning Objectives

1. Understand feature-wise contributions to model training
2. Analyze feature interactions and their dynamics
3. Develop interpretability insights
4. Compare feature-wise vs full training
5. Explore training dynamics from a feature perspective

## Key Insights

- Individual features contribute differently to optimization
- Feature interactions reveal complex relationships
- Feature-wise analysis enhances model interpretability
- Training dynamics vary significantly across features
