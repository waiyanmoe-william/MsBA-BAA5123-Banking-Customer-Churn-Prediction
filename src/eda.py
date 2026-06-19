#!/usr/bin/env python
# coding: utf-8

# # Bank Customer Churn Prediction - EDA

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
import warnings
import plotly.graph_objects as go
import plotly.express as px

warnings.filterwarnings("ignore")

print("All necessary libraries have been successfully imported!")


# In[2]:


# Visualisation theme — single source of truth for all figures
PALETTE = {
    'retained': '#2A9D8F',
    'churned': '#E76F51',
    'dark': '#264653',
    'accent': '#E9C46A',
    'cream': '#F4F1DE',
    'binary': ['#2A9D8F', '#E76F51'],
    'categorical': ['#264653', '#2A9D8F', '#E9C46A', '#E76F51', '#7209B7'],
}

TEAL_CMAP = mcolors.LinearSegmentedColormap.from_list(
    'teal_ramp', ['#E0F2F1', '#80CBC4', '#26A69A', '#00897B', '#00695C']
)

FONT = {'title': 16, 'subtitle': 13, 'axis': 12, 'tick': 11, 'annot': 10}

plt.rcParams.update({
    'font.family': 'sans-serif',
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.edgecolor': '#CCCCCC',
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.color': '#CCCCCC',
    'axes.titlesize': FONT['title'],
    'axes.labelsize': FONT['axis'],
    'xtick.labelsize': FONT['tick'],
    'ytick.labelsize': FONT['tick'],
})

sns.set_theme(style='whitegrid', font_scale=1.1, palette=PALETTE['binary'])

print("Theme configured.")


# In[3]:


# Define the file path to load the feature-engineered dataset
file_path = '../data/feature_engineered.csv'
df = pd.read_csv(file_path)
df


# In[4]:


df.info()


# # EDA

# ## Correlation Heatmap

# In[5]:


# Select only numerical columns
numeric_df = df.select_dtypes(include=['number'])
corr = numeric_df.corr()

# Mask upper triangle to reduce visual noise
mask = np.triu(np.ones_like(corr, dtype=bool))

fig, ax = plt.subplots(figsize=(14, 10))
sns.heatmap(
    corr, mask=mask, annot=True, fmt=".2f",
    cmap=TEAL_CMAP, linewidths=0.8, linecolor='white',
    annot_kws={'size': FONT['annot']},
    cbar_kws={'shrink': 0.8, 'label': 'Correlation Coefficient'},
    vmin=-1, vmax=1, ax=ax
)

ax.set_title('Feature Correlation Matrix', fontsize=FONT['title'], fontweight='bold', pad=20)
ax.tick_params(axis='both', labelsize=FONT['tick'])
plt.tight_layout()
plt.show()


# # Churn Rate Comparison (Stacked Bar Chart)

# In[6]:


# Churn rate by categorical features
categorical_columns = ["Geography", "Gender", "Tenure_Group"]
titles = ["Churn Rate by Geography", "Churn Rate by Gender", "Churn Rate by Tenure Group"]

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Churn Rate Across Customer Segments', fontsize=FONT['title'], fontweight='bold', y=1.02)

for i, (col, title) in enumerate(zip(categorical_columns, titles)):
    churn_rate = df.groupby(col)['Exited'].mean().reset_index()
    
    ax = sns.barplot(
        x=col, y='Exited', data=churn_rate,
        palette=[PALETTE['retained'], PALETTE['accent'], PALETTE['churned']][:len(churn_rate)],
        ax=axes[i], edgecolor=PALETTE['dark'], linewidth=0.8
    )
    
    for p in ax.patches:
        ax.annotate(
            f'{p.get_height():.1%}',
            (p.get_x() + p.get_width() / 2, p.get_height()),
            ha='center', va='bottom',
            fontsize=FONT['annot'] + 1, fontweight='bold', color=PALETTE['dark']
        )
    
    axes[i].set_title(title, fontsize=FONT['subtitle'], fontweight='bold')
    axes[i].set_ylabel('Churn Rate' if i == 0 else '', fontsize=FONT['axis'])
    axes[i].set_xlabel('')
    axes[i].tick_params(axis='x', rotation=0)
    axes[i].set_ylim(0, churn_rate['Exited'].max() * 1.25)

plt.subplots_adjust(wspace=0.3)
plt.tight_layout()
plt.show()


# # Stacked Bar Chart (Best for Multi-Categorical Churn Rate)

# In[7]:


# Proportion of churn across categorical features — one subplot per category
categorical_columns = ["Geography", "Gender", "Tenure_Group"]
titles = ["Geography", "Gender", "Tenure Group"]

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Churn Proportion Within Each Category', fontsize=FONT['title'], fontweight='bold', y=1.02)

palette_map = {0: PALETTE['retained'], 1: PALETTE['churned']}

for i, (col, title) in enumerate(zip(categorical_columns, titles)):
    sns.histplot(
        data=df, x=col, hue='Exited', multiple='fill',
        palette=palette_map, stat='proportion',
        edgecolor='white', linewidth=0.8, ax=axes[i]
    )
    
    axes[i].set_title(title, fontsize=FONT['subtitle'], fontweight='bold')
    axes[i].set_ylabel('Proportion' if i == 0 else '', fontsize=FONT['axis'])
    axes[i].set_xlabel('')
    axes[i].tick_params(axis='x', rotation=0)
    
    legend = axes[i].get_legend()
    if legend:
        legend.set_title('Status')
        for text, label in zip(legend.texts, ['Retained', 'Churned']):
            text.set_text(label)

plt.subplots_adjust(wspace=0.3)
plt.tight_layout()
plt.show()


# In[8]:


# Churn rate and customer distribution by country
geo_data = df.groupby("Geography").agg(
    Churn_Rate=("Exited", "mean"),
    Customer_Count=("Exited", "count")
).reset_index()

geo_data["lat"] = geo_data["Geography"].map({"France": 46.603354, "Spain": 40.463667, "Germany": 51.165691})
geo_data["lon"] = geo_data["Geography"].map({"France": 1.888334, "Spain": -3.74922, "Germany": 10.451526})

fig = px.scatter_geo(
    geo_data, lat="lat", lon="lon",
    size="Customer_Count",
    color="Churn_Rate",
    hover_name="Geography",
    text="Geography",
    color_continuous_scale=[[0, PALETTE['retained']], [1, PALETTE['churned']]],
    size_max=40,
    title="Germany Leads in Churn Rate Despite Fewer Customers",
    projection="natural earth"
)

fig.update_traces(textposition='top center', textfont=dict(size=14, color=PALETTE['dark']))
fig.update_layout(
    geo=dict(scope='europe', showframe=False, showcoastlines=True, coastlinecolor='#CCCCCC'),
    coloraxis_colorbar=dict(title='Churn Rate'),
    title_font=dict(size=16),
    width=800, height=500
)
fig.show()


# ## Pair Plot

# In[9]:


# Pair plot of key numerical features by churn status
plot_data = df[['CreditScore', 'Age', 'Balance', 'NumOfProducts']].copy()
plot_data['Churn Status'] = df['Exited'].map({0: 'Retained', 1: 'Churned'})

pairplot = sns.pairplot(
    plot_data, hue='Churn Status',
    palette={'Retained': PALETTE['retained'], 'Churned': PALETTE['churned']},
    plot_kws={'alpha': 0.4, 's': 25, 'edgecolor': 'none'},
    diag_kws={'alpha': 0.6, 'edgecolor': 'none'},
    height=2.5, aspect=1.1
)

pairplot.fig.suptitle('Pair Plot of Key Features by Churn Status', fontsize=FONT['title'], fontweight='bold', y=1.02)
plt.show()


# # Feature Correlation with Churn (Bar Chart)

# In[10]:


# Feature correlation with churn — horizontal bar chart
numeric_df = df.select_dtypes(include=['number'])
corr_matrix = numeric_df.corr()

churn_corr = corr_matrix["Exited"].drop("Exited").sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(10, 7))

colors = [PALETTE['churned'] if v > 0 else PALETTE['retained'] for v in churn_corr.values]

bars = ax.barh(churn_corr.index, churn_corr.values, color=colors, edgecolor='white', linewidth=0.5, height=0.7)

for bar, val in zip(bars, churn_corr.values):
    ha = 'left' if val >= 0 else 'right'
    offset = 0.005 if val >= 0 else -0.005
    ax.text(val + offset, bar.get_y() + bar.get_height() / 2,
            f'{val:.3f}', ha=ha, va='center', fontsize=FONT['annot'], fontweight='bold', color=PALETTE['dark'])

ax.axvline(0, color=PALETTE['dark'], linestyle='-', linewidth=0.8)
ax.set_title('Feature Correlation with Churn', fontsize=FONT['title'], fontweight='bold', pad=15)
ax.set_xlabel('Pearson Correlation Coefficient', fontsize=FONT['axis'])
ax.set_ylabel('')
ax.grid(axis='x', alpha=0.3)
ax.grid(axis='y', visible=False)

plt.tight_layout()
plt.show()


# # Box Plot Analysis for Customer Segments

# In[ ]:


# Box plot comparison: churned vs retained across key features
num_features = ["CreditScore", "Age", "Balance", "NumOfProducts", "EstimatedSalary", "Credit_Age_Ratio"]

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Feature Distributions: Retained vs Churned Customers', fontsize=FONT['title'], fontweight='bold', y=1.01)

for i, col in enumerate(num_features):
    row, col_idx = divmod(i, 3)
    ax = axes[row, col_idx]
    
    sns.boxplot(
        x="Exited", y=col, data=df,
        palette=[PALETTE['retained'], PALETTE['churned']], ax=ax,
        width=0.5, linewidth=1.2,
        flierprops=dict(marker='o', markersize=3, alpha=0.4)
    )
    
    ax.set_xticklabels(['Retained', 'Churned'])
    ax.set_title(col, fontsize=FONT['subtitle'], fontweight='bold')
    ax.set_xlabel('')
    ax.set_ylabel('')

plt.tight_layout()
plt.show()


# # Comparative Distribution of Key Features for Churned vs. Retained Customers

# In[ ]:


# Distribution comparison: churned vs retained for key continuous features
features = ["CreditScore", "Age", "Balance"]

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Distribution Comparison: Churned vs Retained', fontsize=FONT['title'], fontweight='bold', y=1.02)

for i, col in enumerate(features):
    ax = axes[i]
    
    retained = df[df['Exited'] == 0][col]
    churned = df[df['Exited'] == 1][col]
    
    ax.hist(retained, bins=30, alpha=0.5, color=PALETTE['retained'], label='Retained', edgecolor='white', linewidth=0.5)
    ax.hist(churned, bins=30, alpha=0.5, color=PALETTE['churned'], label='Churned', edgecolor='white', linewidth=0.5)
    
    sns.kdeplot(retained, ax=ax, color=PALETTE['retained'], linewidth=2)
    sns.kdeplot(churned, ax=ax, color=PALETTE['churned'], linewidth=2)
    
    ret_med = retained.median()
    ch_med = churned.median()
    ax.axvline(ret_med, color=PALETTE['retained'], linestyle='--', linewidth=1.5, alpha=0.8)
    ax.axvline(ch_med, color=PALETTE['churned'], linestyle='--', linewidth=1.5, alpha=0.8)
    
    y_top = ax.get_ylim()[1]
    ax.text(ret_med, y_top * 0.92, f'Med: {ret_med:.0f}', ha='center',
            fontsize=FONT['annot'] - 1, color=PALETTE['retained'], fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor=PALETTE['retained'], alpha=0.8))
    ax.text(ch_med, y_top * 0.82, f'Med: {ch_med:.0f}', ha='center',
            fontsize=FONT['annot'] - 1, color=PALETTE['churned'], fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor=PALETTE['churned'], alpha=0.8))
    
    ax.set_title(col, fontsize=FONT['subtitle'], fontweight='bold')
    ax.set_xlabel(col, fontsize=FONT['axis'])
    ax.set_ylabel('Frequency' if i == 0 else '', fontsize=FONT['axis'])
    ax.legend(fontsize=FONT['annot'])

plt.tight_layout()
plt.show()


# In[ ]:




