#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# Suppress output during installation
import subprocess
import sys

# Function to silently install packages
def silent_install(package):
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"{package} installed successfully.")
    except Exception as e:
        print(f"Failed to install {package}: {e}")

# Install necessary packages
silent_install("shap")

# Install lightgbm if not available
try:
    import lightgbm
    print("lightgbm is already installed.")
except ModuleNotFoundError:
    silent_install("lightgbm")

# Install xgboost if not available
try:
    import xgboost
    print("xgboost is already installed.")
except ModuleNotFoundError:
    silent_install("xgboost")

# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import math
import warnings
import time
import plotly.graph_objects as go
import plotly.express as px

from matplotlib.cm import get_cmap
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split, cross_val_score, KFold, GridSearchCV
from sklearn.feature_selection import SelectKBest, chi2, SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, log_loss, 
    roc_auc_score, precision_score, recall_score, f1_score, 
    matthews_corrcoef, precision_recall_curve, average_precision_score, roc_curve
)
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTETomek
from imblearn.under_sampling import RandomUnderSampler

# Ignore warnings
warnings.filterwarnings("ignore")

print("All necessary libraries have been successfully imported!")


# In[2]:


# Load the dataset
df = pd.read_csv('../data/churn_modelling.csv')
df


# # Data Cleaning

# In[3]:


#Check for missing values
df.isnull().sum()


# In[4]:


# Check for duplicate rows 
duplicate_rows = df.duplicated()
num_duplicates = duplicate_rows.sum()
print(f"Number of duplicate rows: {num_duplicates}")


# # Dataset Summary

# In[5]:


df.info()


# In[6]:


# Generating the statistical summary
stat_summary = df.describe()
print(stat_summary)


# # Detecting Outliers

# In[7]:


# Function to detect outliers using IQR method
def detect_outliers(df):
   outliers_dict = {}
   
   # Only select numeric columns, excluding CustomerId and RowNumber
   numeric_columns = df.select_dtypes(include=[np.number]).columns
   columns_to_check = [col for col in numeric_columns if col not in ['CustomerId', 'RowNumber', 'Exited']]
   
   for column in columns_to_check:
       # Calculate Q1, Q3, and IQR
       Q1 = df[column].quantile(0.25)
       Q3 = df[column].quantile(0.75)
       IQR = Q3 - Q1
       
       # Calculate outlier bounds
       lower_bound = Q1 - 1.5 * IQR
       upper_bound = Q3 + 1.5 * IQR
       
       # Find outliers
       outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)][column]
       
       if len(outliers) > 0:
           outliers_dict[column] = {
               'count': len(outliers),
               'percentage': (len(outliers) / len(df)) * 100,
               'lower_bound': lower_bound,
               'upper_bound': upper_bound,
               'outliers': outliers
           }
   
   return outliers_dict

# Detect outliers in original DataFrame 'df'
outliers = detect_outliers(df)

# Print results and visualize
for column, stats in outliers.items():
   print(f"\nOutliers in {column}:")
   print(f"Count: {stats['count']}")
   print(f"Percentage: {stats['percentage']:.2f}%")
   print(f"Lower bound: {stats['lower_bound']:.2f}")
   print(f"Upper bound: {stats['upper_bound']:.2f}")
   
   # Create subplot with boxplot and distribution
   fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
   
   # Boxplot
   sns.boxplot(x=df[column], ax=ax1)
   ax1.set_title(f'Boxplot of {column}')
   
   # Distribution plot
   sns.histplot(data=df, x=column, kde=True, ax=ax2)
   ax2.axvline(stats['lower_bound'], color='r', linestyle='--', label='Lower bound')
   ax2.axvline(stats['upper_bound'], color='r', linestyle='--', label='Upper bound')
   ax2.set_title(f'Distribution of {column}')
   ax2.legend()
   
   plt.tight_layout()
   plt.show()

   # Print some statistics about the outliers
   print("\nOutlier Statistics:")
   print(df[df[column].isin(stats['outliers'])][column].describe())


# # Dataset Manipulation

# In[ ]:


# Drop unnecessary columns
df = df.drop(columns=["CustomerId", "Surname", "RowNumber"])

# Feature Engineering

# 1. Credit Score to Age ratio (credit history length indicator)
df['Credit_Age_Ratio'] = df['CreditScore'] / df['Age']

# 2. Tenure Groups
df['Tenure_Group'] = pd.qcut(df['Tenure'], 
                             q=4, 
                             labels=['New', 'Developing', 'Mature', 'Loyal'])

# Save feature-engineered dataset
feature_engineered_path = '../data/feature_engineered.csv'
df.to_csv(feature_engineered_path, index=False)

print(f"Feature-engineered dataset saved to: {feature_engineered_path}")


# In[ ]:


# Load the feature-engineered dataset
feature_engineered_path = '../data/feature_engineered.csv'
df = pd.read_csv(feature_engineered_path)

# Label Encoding for Gender
le = LabelEncoder()
df["Gender"] = le.fit_transform(df["Gender"])

# One-Hot Encoding for categorical features
categorical_columns = ['Geography', 'Tenure_Group']
dummy_features = pd.get_dummies(df[categorical_columns], prefix=categorical_columns)

df = pd.concat([df, dummy_features], axis=1)
df = df.drop(columns=categorical_columns)

# Select Target Variable
y = df["Exited"]
df = df.drop(columns="Exited")

# Standardize Numerical Data
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df)

# Create final cleaned dataset
cleaned_data = pd.DataFrame(data=scaled_data, columns=df.columns)

# Save cleaned dataset
cleaned_data_path = '../data/cleaned_with_target.csv'
cleaned_data.to_csv(cleaned_data_path, index=False)

print(f"Cleaned dataset saved to: {cleaned_data_path}")


# In[10]:


# Combine features and target variable
data_with_target = pd.concat([cleaned_data, pd.Series(y, name='Exited')], axis=1)

# Function to calculate VIF
def calculate_vif(data):
    vif_df = pd.DataFrame()
    vif_df["Feature"] = data.columns
    vif_df["VIF"] = [variance_inflation_factor(data.values, i) for i in range(data.shape[1])]
    return vif_df.sort_values('VIF', ascending=False)

# Calculate initial VIF
vif_results = calculate_vif(data_with_target)

# Display initial VIF results
print("Initial VIF Scores (including target variable):")
print(vif_results)

# Identify high VIF features (VIF > 5)
high_vif = vif_results[vif_results['VIF'] > 5]
print("\nFeatures with high VIF (>5):")
print(high_vif)

# Keep track of features to remove
features_to_remove = []

# Iteratively remove highest VIF feature until all VIF values are below threshold
vif_threshold = 5
while True:
    vif_df = calculate_vif(data_with_target)
    # Don't remove target variable even if it has high VIF
    vif_df_no_target = vif_df[vif_df['Feature'] != 'Exited']
    if vif_df_no_target['VIF'].max() > vif_threshold:
        feature_to_remove = vif_df_no_target.iloc[0]['Feature']
        features_to_remove.append(feature_to_remove)
        data_with_target = data_with_target.drop(columns=[feature_to_remove])
        print(f"\nRemoved feature {feature_to_remove} with VIF {vif_df_no_target['VIF'].max():.2f}")
    else:
        break

print("\nFinal VIF values after removing high VIF features:")
print(calculate_vif(data_with_target))

print("\nFeatures removed due to high VIF:", features_to_remove)

# Update cleaned_data by removing the high VIF features
cleaned_data = cleaned_data.drop(columns=features_to_remove)

# Print shape of final cleaned_data
print("\nFinal shape of cleaned_data:", cleaned_data.shape)
print("\nRemaining features in cleaned_data:", cleaned_data.columns.tolist())


# In[11]:


#Check for missing values again
cleaned_data.isnull().sum()


# In[12]:


cleaned_data


# In[13]:


cleaned_data_with_target = pd.concat([cleaned_data, pd.Series(y, name='Exited')], axis=1)
file_path = '../data/cleaned_with_target.csv'
cleaned_data_with_target.to_csv(file_path, index=False)
print(f"File saved successfully at: {file_path}")


# # Preparing the model

# In[14]:


# Test-Train Split
X = cleaned_data

X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=True, random_state=42) #if test_size not specified, default to 0.25
X_train #output is 75% training, 0.75 * 918 = 688


# In[ ]:


# List of columns to compare
columns_to_compare = [
    'CreditScore', 'Gender', 'Age', 'Tenure', 'Balance', 
    'NumOfProducts', 'HasCrCard', 'IsActiveMember', 'EstimatedSalary',
    'Geography_France', 'Geography_Spain', 
    'Tenure_Group_Developing', 'Tenure_Group_Mature'
]

# Set up the subplot grid - 2 rows (Original & Train), dynamic column width
fig, axes = plt.subplots(2, len(columns_to_compare), figsize=(18, 10))

# Loop through the columns and create histograms for original and train datasets
for i, column in enumerate(columns_to_compare):
    # Format title to avoid overlap (split into two lines)
    column_title = column.replace("_", " ")  
    formatted_title = "\n".join(column_title.split())  

    # Original data on top row
    cleaned_data[column].hist(ax=axes[0, i], color='blue', alpha=0.7)
    axes[0, i].set_title(f'Original:\n{formatted_title}', fontsize=10)
    
    # Train data on bottom row
    X_train[column].hist(ax=axes[1, i], color='purple', alpha=0.7)
    axes[1, i].set_title(f'Training:\n{formatted_title}', fontsize=10)

plt.tight_layout(pad=3.0)  
plt.show()


# # Class Balance Detection

# In[ ]:


# Plot class balance
plt.figure(figsize=(6,4))
sns.countplot(x=y_train, palette=["blue", "purple"]) 
plt.title("Class Distribution in Training Set")
plt.xlabel("Exited (Target Variable)")
plt.ylabel("Count")
plt.show()


# # Model Selection

# In[ ]:


# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set the random seed for reproducibility
seed = 42

# Define models
models = [
    ('LR_L2', LogisticRegression(penalty='l2', random_state=seed)),
    ('KNN7', KNeighborsClassifier(7)),
    ('CART', DecisionTreeClassifier(random_state=seed)),
    ('NB', GaussianNB()),
    ('SVM Linear', SVC(kernel='linear', gamma='auto', probability=True, random_state=seed)),
    ('GBM', GradientBoostingClassifier(n_estimators=100, max_features='sqrt', random_state=seed)),
    ('RF_Gini100', RandomForestClassifier(criterion='gini', n_estimators=100, random_state=seed)),
    ('MLP', MLPClassifier(max_iter=300, random_state=seed))
]

# Load your data here
# X_train, y_train = load_your_data()

# Set up 10-fold cross-validation
kf = KFold(n_splits=10, shuffle=True, random_state=seed)

# Function to evaluate models
def evaluate_models(models, X, y, kf):
    results = []
    model_names = []
    for name, model in models:
        cv_scores = cross_val_score(model, X, y, cv=kf, scoring='accuracy')
        results.append(cv_scores)
        model_names.append(name)
        print(f"{name}: Mean={cv_scores.mean():.4f}, Std={cv_scores.std():.4f}")
    return results, model_names

# Evaluate models without class balancing
print("Without Class Balancing:")
results_no_balance, model_names = evaluate_models(models, X_train, y_train, kf)

# Apply SMOTE to balance the training dataset
print("\nWith SMOTE Balancing:")
smote = SMOTE(random_state=seed)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
results_with_smote, _ = evaluate_models(models, X_train_smote, y_train_smote, kf)

# Apply Combined SMOTE and Random Undersampling
print("\nWith SMOTE and Random Undersampling:")
smotetomek = SMOTETomek(random_state=seed)
X_train_combined, y_train_combined = smotetomek.fit_resample(X_train, y_train)
results_with_combined, _ = evaluate_models(models, X_train_combined, y_train_combined, kf)

# Analyze the best models based on average performance
print("\nTop Model Analysis:")
avg_scores_no_balance = [r.mean() for r in results_no_balance]
avg_scores_with_smote = [r.mean() for r in results_with_smote]
avg_scores_with_combined = [r.mean() for r in results_with_combined]

# Combine and compare results
top_models = sorted(zip(model_names, avg_scores_no_balance, avg_scores_with_smote, avg_scores_with_combined),
                    key=lambda x: max(x[1], x[2], x[3]), reverse=True)[:4]

print("\nTop 4 Models:")
for model, score_no_bal, score_smote, score_combined in top_models:
    print(f"{model}: No Balancing = {score_no_bal:.4f}, SMOTE = {score_smote:.4f}, SMOTE + RU = {score_combined:.4f}")


# In[ ]:


# Define colors from the "BuPu" colormap for the lines
colors = sns.color_palette("BuPu", len(top_models))

plt.figure(figsize=(10, 6))

# Loop through each model and plot the accuracy across different balancing methods
for i, (model, score_no_bal, score_smote, score_combined) in enumerate(top_models):
    accuracies = [score_no_bal, score_smote, score_combined]
    
    # Plot the accuracy trend line
    plt.plot(["No Balancing", "SMOTE", "SMOTE + RU"], 
             accuracies, marker="o", linestyle="-", color=colors[i], label=model, linewidth=2)

    # Add data labels above each point
    for j, score in enumerate(accuracies):
        plt.text(j, score + 0.002, f"{score:.4f}", ha="center", fontsize=11, fontweight="bold", color=colors[i])

# Titles and Labels
plt.xlabel("Balancing Method", fontsize=12, fontweight="bold")
plt.ylabel("Accuracy", fontsize=12, fontweight="bold")
plt.title("Accuracy Trends Across Balancing Methods for Top Models", fontsize=14, fontweight="bold")

# Custom legend styling
plt.legend(title="Top Models", fontsize=10, title_fontsize=12, loc="lower right")

# Grid Styling
plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.show()


# In[ ]:


# Store results of top 4 models
best_methods = {}

# Iterate over top models and choose the best method
for model, score_no_bal, score_smote, score_combined in top_models:
    best_score = max(score_no_bal, score_smote, score_combined)
    
    if best_score == score_no_bal:
        best_method = "No Balancing"
    elif best_score == score_smote:
        best_method = "SMOTE"
    else:
        best_method = "SMOTE + Undersampling"

    best_methods[model] = (best_score, best_method)

# Assign the selected models to a variable for future use
final_models = best_methods  

print("\nFinal Recommended Approach for Each Model:")
print(f"{'Model':<15}{'Best Accuracy':<15}{'Recommended Method'}")
print("=" * 50)
for model, (best_score, best_method) in final_models.items():
    print(f"{model:<15}{best_score:.4f}       {best_method}")


# # Selection of top 4 Models

# In[ ]:


# Ensure final_models is defined
if 'final_models' not in locals():
    raise ValueError("Error: final_models is not defined. Run model selection first.")

# Initialize dictionaries for balanced training data
X_train_balanced = {}
y_train_balanced = {}

# Apply the best balancing method for each selected model
for model_name, (_, best_method) in final_models.items():
    if best_method == "No Balancing":
        X_train_balanced[model_name] = X_train
        y_train_balanced[model_name] = y_train
    elif best_method == "SMOTE":
        smote = SMOTE(random_state=42)
        X_train_balanced[model_name], y_train_balanced[model_name] = smote.fit_resample(X_train, y_train)
    elif best_method == "SMOTE + Undersampling":
        smotetomek = SMOTETomek(random_state=42)
        X_train_balanced[model_name], y_train_balanced[model_name] = smotetomek.fit_resample(X_train, y_train)


# In[ ]:


# Initialize a dictionary to store trained models and predictions
trained_models = {}
predictions = {}

# Define model structures
model_classes = {
    "CART": DecisionTreeClassifier(random_state=42),
    "GBM": GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42),
    "MLP": MLPClassifier(max_iter=300, random_state=42),
    "RF_Gini100": RandomForestClassifier(criterion='gini', n_estimators=100, random_state=42)
}

# Train each model using its selected best balancing method
for model_name, model in model_classes.items():
    if model_name in final_models:
        best_method = final_models[model_name][1]  # Retrieve best balancing method

        # Select appropriate training data
        X_train_selected, y_train_selected = X_train_balanced[model_name], y_train_balanced[model_name]

        # Train model
        model.fit(X_train_selected, y_train_selected)

        # Store trained model
        trained_models[model_name] = model

        # Make predictions
        predictions[model_name] = model.predict(X_test)

# Store individual model predictions
y_pred_cart = predictions["CART"]
y_pred_gbm = predictions["GBM"]
y_pred_mlp = predictions["MLP"]
y_pred_rf_gini = predictions["RF_Gini100"]


# In[ ]:


# Initialize DataFrame for results
model_results = pd.DataFrame(columns=['Model', 'Accuracy', 'Precision', 'Sensitivity', 'Specificity', 'F1 Score', 'ROC', 'Log_Loss', 'Matthews Corrcoef'])

# Iterate through trained models to compute evaluation metrics
for model_name, model in trained_models.items():
    predictions = model.predict(X_test)  
    probabilities = model.predict_proba(X_test)[:, 1]  

    CM = confusion_matrix(y_test, predictions)
    TN, FP, FN, TP = CM.ravel()
    
    # Calculate performance metrics
    specificity = TN / (TN + FP)
    loss_log = log_loss(y_test, predictions)
    acc = accuracy_score(y_test, predictions)
    roc = roc_auc_score(y_test, probabilities) 
    prec = precision_score(y_test, predictions)
    rec = recall_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)
    mathew = matthews_corrcoef(y_test, predictions)
    
    # Store results dynamically
    results = pd.DataFrame([[model_name, acc, prec, rec, specificity, f1, roc, loss_log, mathew]],
                           columns=['Model', 'Accuracy', 'Precision', 'Sensitivity', 'Specificity', 'F1 Score', 'ROC', 'Log_Loss', 'Matthews Corrcoef'])
    
    model_results = pd.concat([model_results, results], ignore_index=True)

model_results


# In[ ]:


# Initialize DataFrame for storing results
model_results = pd.DataFrame(columns=['Model', 'Accuracy', 'Precision', 'Sensitivity', 'Specificity', 'F1 Score', 'ROC', 'Log_Loss', 'Matthews Corrcoef'])

# Iterate through trained models to compute evaluation metrics
for model_name, model in trained_models.items():
    predictions = model.predict(X_test)  
    probabilities = model.predict_proba(X_test)[:, 1]  

    CM = confusion_matrix(y_test, predictions)
    TN, FP, FN, TP = CM.ravel()
    
    # Calculate performance metrics
    specificity = TN / (TN + FP)
    loss_log = log_loss(y_test, predictions)
    acc = accuracy_score(y_test, predictions)
    roc = roc_auc_score(y_test, probabilities)  
    prec = precision_score(y_test, predictions)
    rec = recall_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)
    mathew = matthews_corrcoef(y_test, predictions)
    
    # Store results dynamically
    results = pd.DataFrame([[model_name, acc, prec, rec, specificity, f1, roc, loss_log, mathew]],
                           columns=['Model', 'Accuracy', 'Precision', 'Sensitivity', 'Specificity', 'F1 Score', 'ROC', 'Log_Loss', 'Matthews Corrcoef'])
    
    model_results = pd.concat([model_results, results], ignore_index=True)

# Display the final results
model_results


# In[ ]:


# Convert results to a DataFrame for visualization
metrics_df = model_results.melt(id_vars="Model", var_name="Metric", value_name="Value")

# Define color palette
cmap = get_cmap("BuPu")
model_count = metrics_df['Model'].nunique()
colors = cmap(np.linspace(0.3, 0.7, model_count))

# Create a bar plot for model performance comparison
plt.figure(figsize=(12, 6))
sns.barplot(data=metrics_df, x='Metric', y='Value', hue='Model', palette=colors)
plt.title('Performance Metrics Across Models')
plt.xticks(rotation=45)
plt.legend(title='Model')
plt.show()


# # Performance evaluation for Top 3 Models

# In[ ]:


# Function to plot ROC curve
def roc_auc_plot(y_true, y_proba, label='', linestyle='-', linewidth=1.5):
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc_score = roc_auc_score(y_true, y_proba)
    ax.plot(fpr, tpr, linestyle=linestyle, linewidth=linewidth, label=f"{label} (AUC = {auc_score:.3f})")

# Initialize the plot
fig, ax = plt.subplots(figsize=(12, 8))

# Plot ROC curves for each model from trained_models
roc_auc_plot(y_test, trained_models["RF_Gini100"].predict_proba(X_test)[:, 1], label='RF_Gini100', linestyle='-')
roc_auc_plot(y_test, trained_models["GBM"].predict_proba(X_test)[:, 1], label='GBM', linestyle='-.')
roc_auc_plot(y_test, trained_models["MLP"].predict_proba(X_test)[:, 1], label='MLP', linestyle='-.')

# Plot diagonal line for random guessing
ax.plot([0, 1], [0, 1], color='k', linestyle='--', linewidth=0.5)

# Labels and title
ax.legend(loc="lower right")
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_xlim([0, 1])
ax.set_ylim([0, 1])
ax.set_title('ROC Curves for Top Models')

# Show plot
plt.show()


# In[ ]:


# Function to plot Precision-Recall curve
def pr_curve_plot(y_true, y_proba, label='', linestyle='-', linewidth=1.5):
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    avg_precision = average_precision_score(y_true, y_proba)
    ax.plot(recall, precision, linestyle=linestyle, linewidth=linewidth, 
            label=f"{label} (AP = {avg_precision:.3f})")

# Initialize the plot
fig, ax = plt.subplots(figsize=(12, 8))

# Plot Precision-Recall curves for each model from trained_models
pr_curve_plot(y_test, trained_models["RF_Gini100"].predict_proba(X_test)[:, 1], label='RF_Gini100', linestyle='-')
pr_curve_plot(y_test, trained_models["GBM"].predict_proba(X_test)[:, 1], label='GBM', linestyle='-.')
pr_curve_plot(y_test, trained_models["MLP"].predict_proba(X_test)[:, 1], label='MLP', linestyle='--')

# Plot baseline for random predictions (no-skill classifier)
no_skill = y_test.mean()  # Fraction of positive class (churners)
ax.plot([0, 1], [no_skill, no_skill], color='k', linestyle='--', linewidth=0.5, 
        label=f'Random (AP = {no_skill:.3f})')

# Customize the plot
ax.legend(loc="lower left")
ax.set_xlabel('Recall')
ax.set_ylabel('Precision')
ax.set_xlim([0, 1])
ax.set_ylim([0, 1])
ax.set_title('Precision-Recall Curves Comparison')
ax.grid(True)

# Show plot
plt.show()


# # Feature Selection

# In[ ]:


# Selecting top 10 most correlated Features
num_feats=11

def cor_selector(X, y,num_feats):
    cor_list = []
    feature_name = X.columns.tolist()
    
    # calculate the correlation with y for each feature
    for i in X.columns.tolist():
        cor = np.corrcoef(X[i], y)[0, 1]
        cor_list.append(cor)
        
    # replace NaN with 0
    cor_list = [0 if np.isnan(i) else i for i in cor_list]
    
    # feature name
    cor_feature = X.iloc[:,np.argsort(np.abs(cor_list))[-num_feats:]].columns.tolist()
    
    # feature selection? 0 for not select, 1 for select
    cor_support = [True if i in cor_feature else False for i in feature_name]
    return cor_support, cor_feature
    
cor_support, cor_feature = cor_selector(X, y,num_feats)

# Print Summary
print("\nSelected features:")
for feature in cor_feature:
    print(f"- {feature}")


# In[ ]:


# Define Number of Features to Select
num_feats = 11  

# Normalize X for the Chi-squared test
X_norm = MinMaxScaler().fit_transform(X)

# Select top 'num_feats' features based on the Chi-squared test
chi_selector = SelectKBest(chi2, k=num_feats)
chi_selector.fit(X_norm, y)

# Get Selected Features & Scores
chi_support = chi_selector.get_support()  
chi_feature = X.columns[chi_support].tolist()  
chi_scores = chi_selector.scores_[chi_support]  

# Print Selected Features
print("\nSelected Features based on Chi-squared test:")
for feature, score in zip(chi_feature, chi_scores):
    print(f"- {feature}: {score:.2f}")

# Visualization of the Chi-squared values
plt.figure(figsize=(10, 6))
cmap = get_cmap("BuPu")  
colors = cmap(np.linspace(0.3, 0.9, num_feats))  

# Sort Features by Chi-squared Score
sorted_idx = np.argsort(chi_scores)[::-1]  
sorted_features = np.array(chi_feature)[sorted_idx]  
sorted_scores = np.array(chi_scores)[sorted_idx]  

# Bar Chart for Visualization
plt.bar(sorted_features, sorted_scores, color=colors)
plt.xlabel('Features', fontsize=12)
plt.ylabel('Chi-squared Statistic', fontsize=12)
plt.title('Chi-squared Values of Selected Features', fontsize=14, fontweight="bold")
plt.xticks(rotation=45, ha="right")
plt.grid(axis='y', linestyle="--", alpha=0.5)

# Display Plot
plt.show()


# # Narrowed down to top 2 Models

# ## 1. Train GBM and Extract Feature Importances

# In[ ]:


# Train GBM classifier
gbm = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.15,
    max_depth=4,
    random_state=42
)
gbm.fit(X_train, y_train)

# Feature importances from GBM
gbm_importance = pd.DataFrame({
    'feature': X_train.columns,
    'importance': gbm.feature_importances_
}).sort_values('importance', ascending=False)

# Select top 5 features
top_n = 5
gbm_selected_features = gbm_importance.head(top_n)['feature'].tolist()

# Create support mask
gbm_support = np.array([col in gbm_selected_features for col in X_train.columns])

# Print GBM selected features
print("\n GBM Selected Features:")
for feature in gbm_selected_features:
    importance = gbm_importance[gbm_importance['feature'] == feature]['importance'].values[0]
    print(f"- {feature}: {importance:.4f}")


# ## 2. Train Random Forest (RF_Gini100) and Extract Feature Importances

# In[ ]:


# Train Random Forest classifier
rf = RandomForestClassifier(
    n_estimators=100,
    criterion='gini',
    random_state=42
)
rf.fit(X_train, y_train)

# Feature importances from Random Forest
rf_importance = pd.DataFrame({
    'feature': X_train.columns,
    'importance': rf.feature_importances_
}).sort_values('importance', ascending=False)

# Select top 5 features
rf_selected_features = rf_importance.head(top_n)['feature'].tolist()

# Create support mask
rf_support = np.array([col in rf_selected_features for col in X_train.columns])

# Print RF selected features
print("\n Random Forest Selected Features:")
for feature in rf_selected_features:
    importance = rf_importance[rf_importance['feature'] == feature]['importance'].values[0]
    print(f"- {feature}: {importance:.4f}")


# ## 3. Compare Common Features Between GBM & RF

# In[ ]:


# Find common features between GBM and RF
common_features = set(gbm_selected_features) & set(rf_selected_features)

# Print common features
print("\n Common Important Features Across GBM and RF:")
for feature in common_features:
    gbm_imp = gbm_importance[gbm_importance['feature'] == feature]['importance'].values[0]
    rf_imp = rf_importance[rf_importance['feature'] == feature]['importance'].values[0]
    print(f"- {feature}: GBM={gbm_imp:.4f}, RF={rf_imp:.4f}")


# ## 4. Combine Feature Selection Across All Methods (Statistical + Model-Based)

# In[ ]:


# Assuming previous correlation (cor_support) and chi-squared (chi_support) feature selection
feature_name = X_train.columns

# Create feature selection summary DataFrame
feature_selection_df = pd.DataFrame({
    'Feature': feature_name,
    'Pearson': cor_support,
    'Chi-2': chi_support,
    'GBM': gbm_support,
    'Random Forest': rf_support
})

# Count total selections per feature
feature_selection_df['Total'] = feature_selection_df.iloc[:, 1:].sum(axis=1)

# Sort by selection frequency
feature_selection_df = feature_selection_df.sort_values(['Total', 'Feature'], ascending=[False, True])

# Reset index for better visualization
feature_selection_df.index = range(1, len(feature_selection_df) + 1)

# Display feature selection summary
print("\nFeature Selection Summary:")
feature_selection_df.head(num_feats)


# ## 5. Analyze Feature Selection Frequency and Method Agreement

# In[ ]:


# Frequency analysis: Features selected by multiple methods
print("\nFeatures by selection frequency:")
for total in range(4, 0, -1):
    features = feature_selection_df[feature_selection_df['Total'] == total]['Feature'].tolist()
    if features:
        print(f"\nSelected by {total} methods:")
        for feat in features:
            methods = feature_selection_df.columns[1:-1][
                feature_selection_df.loc[feature_selection_df['Feature'] == feat].iloc[:, 1:-1].values[0]
            ].tolist()
            print(f"- {feat}: {', '.join(methods)}")

# Agreement analysis between model-based and statistical methods
print("\nMethod Agreement Analysis:")

# Features selected by both statistical methods
statistical_support = feature_selection_df[['Pearson', 'Chi-2']].sum(axis=1) == 2
stats_features = feature_selection_df[statistical_support]['Feature'].tolist()

# Features selected by both ML-based methods
ml_support = feature_selection_df[['GBM', 'Random Forest']].sum(axis=1) == 2
ml_features = feature_selection_df[ml_support]['Feature'].tolist()

# Features selected by all methods
common_features = set(stats_features) & set(ml_features)

if stats_features:
    print("\nFeatures selected by both statistical methods:")
    print(", ".join(stats_features))

if ml_features:
    print("\nFeatures selected by both ML methods:")
    print(", ".join(ml_features))

if common_features:
    print("\nFeatures selected by ALL methods:")
    ", ".join(common_features)


# ## 6. Correlation Between Feature Selection Methods

# In[ ]:


# Compute correlation matrix for feature selection methods
method_correlations = feature_selection_df.iloc[:, 1:-1].corr()

# Print the correlation matrix
print("\nMethod Selection Correlation:")
method_correlations


# In[ ]:


# Displaying the correlation matrix of method selections
method_correlations = feature_selection_df.iloc[:, 1:-1].corr()
plt.figure(figsize=(8, 6))
sns.heatmap(method_correlations, annot=True, cmap='BuPu', fmt=".2f")
plt.title('Correlation Matrix of Feature Selection Methods')
plt.show()


# # Final Model Selection

# In[ ]:


#  Initialize the top 2 models (GBM and RF)
# Random Forest Classifier
rf = RandomForestClassifier(
    n_estimators=100,
    criterion='gini',
    random_state=42
)

# Gradient Boosting Classifier
gbm = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.15,
    max_depth=4,
    random_state=42
)

#  Create the Voting Classifier with GBM and RF
voting_clf = VotingClassifier(
    estimators=[
        ('rf', rf),
        ('gbm', gbm)
    ],
    voting='soft'  # Use soft voting to average predicted probabilities
)

#  Define the hyperparameter grid for weighting the models
param_grid = {
    'weights': [
        [1, 1],  # Equal weight for RF and GBM
        [2, 1],  # Emphasize Random Forest
        [1, 2],  # Emphasize GBM
        [3, 2]   # Custom weight combination favoring RF
    ]
}

#  Define K-Fold Cross-Validation
kf = KFold(n_splits=10, shuffle=True, random_state=42)

#  Perform Grid Search with Cross-Validation
grid_search = GridSearchCV(
    estimator=voting_clf,
    param_grid=param_grid,
    scoring='roc_auc',
    cv=kf,
    verbose=1,
    n_jobs=-1
)

#  Train the model (Track time)
start_fit = time.time()
grid_search.fit(X_train, y_train)
end_fit = time.time()

#  Use the best ensemble model found by GridSearchCV
best_voting_clf = grid_search.best_estimator_

#  Make predictions (Track time)
start_pred = time.time()
y_pred = best_voting_clf.predict(X_test)
y_proba = best_voting_clf.predict_proba(X_test)[:, 1]
end_pred = time.time()

#  Evaluate performance metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_proba)
logloss = log_loss(y_test, y_proba)
mcc = matthews_corrcoef(y_test, y_pred)

#  Calculate Specificity
cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()
specificity = tn / (tn + fp)

#  Time taken for fitting and predicting
fit_time = end_fit - start_fit
predict_time = end_pred - start_pred

#  Display performance results
print("\nModel Performance Metrics:")
print("-" * 50)
print(f"Best parameters found: {grid_search.best_params_}")
print(f"Best cross-validated ROC AUC: {grid_search.best_score_:.3f}")
print(f"Accuracy: {accuracy:.3f}")
print(f"Precision: {precision:.3f}")
print(f"Recall (Sensitivity): {recall:.3f}")
print(f"Specificity: {specificity:.3f}")
print(f"F1-Score: {f1:.3f}")
print(f"ROC-AUC: {roc_auc:.3f}")
print(f"Log Loss: {logloss:.3f}")
print(f"Matthews Correlation Coefficient: {mcc:.3f}")
print(f"Time taken to fit the model: {fit_time:.2f} seconds")
print(f"Time taken to make predictions: {predict_time:.2f} seconds")

#  Detailed Classification Report
print("\nDetailed Classification Report:")
print("-" * 50)
print(classification_report(y_test, y_pred))

#  Plot ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_proba)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'ROC curve (AUC = {roc_auc:.3f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.grid(True)
plt.show()


# In[ ]:


# Ensure GBM is trained and retrieved correctly
gbm = trained_models["GBM"]

# Fit the GBM model (if not already trained)
gbm.fit(X_train, y_train)

# Get feature importances
importances = gbm.feature_importances_

# Create a pandas Series for feature importances
feature_importances = pd.Series(importances, index=X_train.columns).sort_values(ascending=False)

# Create the plot
plt.figure(figsize=(12, 8))
sns.barplot(
    x=feature_importances, 
    y=feature_importances.index,
    color='navy'  
)
# Customize the plot
plt.title('Feature Importances (Gradient Boosting)', pad=20, fontsize=14)
plt.xlabel('Importance', fontsize=12)
plt.ylabel('Features', fontsize=12)

# Add grid for better readability
plt.grid(axis='x', linestyle='--', alpha=0.6)

# Tight layout to prevent label cutoff
plt.tight_layout()

plt.show()

# Print numerical values
print("\nFeature Importances:")
print(feature_importances.round(4))


# In[ ]:




