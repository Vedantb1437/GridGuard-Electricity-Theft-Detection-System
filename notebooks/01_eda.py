"""
01_eda.py — Exploratory Data Analysis
Run as: python notebooks/01_eda.py
Or open as Jupyter: jupytext --to notebook notebooks/01_eda.py
"""

# %% [markdown]
# # Electricity Theft Detection — EDA
# SGCC Dataset: 42,372 consumers, 1,034 daily readings (2014-2016)

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 5)

DATA_PATH   = os.path.join('..', 'data', 'data.csv')
OUTPUT_DIR  = os.path.join('..', 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# %% [markdown]
# ## 1. Load Dataset

# %%
df = pd.read_csv(DATA_PATH)
print(f"Shape: {df.shape}")
print(f"\nFirst 3 rows:")
print(df.iloc[:, :5].head(3))

meta_cols = ['CONS_NO', 'FLAG']
date_cols = [c for c in df.columns if c not in meta_cols]
print(f"\nDate columns: {len(date_cols)} ({date_cols[0]} to {date_cols[-1]})")

# %% [markdown]
# ## 2. Class Distribution

# %%
theft_count  = df['FLAG'].sum()
normal_count = len(df) - theft_count
print(f"Normal: {normal_count} ({normal_count/len(df)*100:.2f}%)")
print(f"Theft:  {theft_count}  ({theft_count/len(df)*100:.2f}%)")

fig, ax = plt.subplots(figsize=(5, 4))
ax.bar(['Normal', 'Theft'], [normal_count, theft_count], color=['#4C9BE8', '#E85C5C'])
ax.set_title('Class Distribution')
ax.set_ylabel('Number of Consumers')
for bar in ax.patches:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200,
            f'{int(bar.get_height()):,}', ha='center', fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'eda_class_distribution.png'), dpi=150)
plt.show()

# %% [markdown]
# ## 3. Missing Value Analysis

# %%
missing_per_row = df[date_cols].isnull().sum(axis=1)
print(f"Total missing values: {df[date_cols].isnull().sum().sum():,}")
print(f"Average missing per consumer: {missing_per_row.mean():.1f} days")
print(f"Consumers with >50% missing: {(missing_per_row > len(date_cols)*0.5).sum()}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(missing_per_row[df['FLAG']==0], bins=50, color='#4C9BE8', alpha=0.7, label='Normal')
axes[0].hist(missing_per_row[df['FLAG']==1], bins=50, color='#E85C5C', alpha=0.7, label='Theft')
axes[0].set_xlabel('Missing Days per Consumer')
axes[0].set_ylabel('Count')
axes[0].set_title('Missing Values Distribution by Class')
axes[0].legend()

missing_per_day = df[date_cols].isnull().sum()
axes[1].plot(range(len(missing_per_day)), missing_per_day.values, color='steelblue', linewidth=0.5)
axes[1].set_xlabel('Day Index')
axes[1].set_ylabel('Missing Values')
axes[1].set_title('Missing Values Over Time')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'eda_missing_values.png'), dpi=150)
plt.show()

# %% [markdown]
# ## 4. Consumption Patterns: Normal vs Theft

# %%
# Sort date columns
date_sorted = sorted(date_cols, key=lambda x: pd.to_datetime(x, format='%Y/%m/%d'))
df_sorted   = df[['CONS_NO', 'FLAG'] + date_sorted].copy()

# Fill NaN for plotting
df_plot = df_sorted.copy()
df_plot[date_sorted] = df_plot[date_sorted].fillna(0)

normal_mean = df_plot[df_plot['FLAG']==0][date_sorted].mean()
theft_mean  = df_plot[df_plot['FLAG']==1][date_sorted].mean()

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(range(len(date_sorted)), normal_mean.values, label='Normal (mean)', color='#4C9BE8', lw=1.5)
ax.plot(range(len(date_sorted)), theft_mean.values,  label='Theft (mean)',  color='#E85C5C', lw=1.5)
ax.set_xlabel('Day Index (2014-01 → 2016-10)')
ax.set_ylabel('Average kWh')
ax.set_title('Average Daily Consumption: Normal vs Theft Consumers')
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'eda_consumption_pattern.png'), dpi=150)
plt.show()

# %% [markdown]
# ## 5. Statistical Features by Class

# %%
stats = pd.DataFrame({
    'mean': df_plot[date_sorted].mean(axis=1),
    'std':  df_plot[date_sorted].std(axis=1),
    'max':  df_plot[date_sorted].max(axis=1),
    'FLAG': df['FLAG']
})

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col in zip(axes, ['mean', 'std', 'max']):
    for flag, color, label in [(0, '#4C9BE8', 'Normal'), (1, '#E85C5C', 'Theft')]:
        data = stats[stats['FLAG']==flag][col]
        ax.hist(data.clip(0, data.quantile(0.99)), bins=60,
                color=color, alpha=0.6, label=label, density=True)
    ax.set_title(f'{col.capitalize()} Consumption Distribution')
    ax.set_xlabel('kWh')
    ax.legend()

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'eda_stats_by_class.png'), dpi=150)
plt.show()

# %% [markdown]
# ## 6. Sample Consumer Profiles

# %%
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
normal_samples = df_plot[df_plot['FLAG']==0].sample(3, random_state=42)
theft_samples  = df_plot[df_plot['FLAG']==1].sample(3, random_state=42)

for i, (_, row) in enumerate(normal_samples.iterrows()):
    axes[0][i].plot(row[date_sorted].values, color='#4C9BE8', lw=0.8)
    axes[0][i].set_title(f'Normal Consumer {i+1}')
    axes[0][i].set_xlabel('Day')
    axes[0][i].set_ylabel('kWh')

for i, (_, row) in enumerate(theft_samples.iterrows()):
    axes[1][i].plot(row[date_sorted].values, color='#E85C5C', lw=0.8)
    axes[1][i].set_title(f'Theft Consumer {i+1}')
    axes[1][i].set_xlabel('Day')
    axes[1][i].set_ylabel('kWh')

plt.suptitle('Sample Consumer Consumption Profiles', fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'eda_consumer_profiles.png'), dpi=150)
plt.show()

print("\nEDA complete! Plots saved to outputs/")
