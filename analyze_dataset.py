import pandas as pd
import numpy as np

df = pd.read_csv('House Price Prediction Dataset.csv')

print('=== SHAPE ===')
print(f'Rows: {df.shape[0]}, Columns: {df.shape[1]}')

print('\n=== DTYPES ===')
print(df.dtypes)

print('\n=== MISSING VALUES ===')
print(df.isnull().sum())

print('\n=== DUPLICATES ===')
print(f'Duplicate rows: {df.duplicated().sum()}')

print('\n=== NUMERICAL STATS ===')
print(df.describe())

print('\n=== CATEGORICAL UNIQUE VALUES ===')
for col in df.select_dtypes(include=[object]).columns:
    print(f'{col}: {df[col].unique().tolist()}')

print('\n=== TARGET DISTRIBUTION ===')
price_min = df['Price'].min()
price_max = df['Price'].max()
price_mean = df['Price'].mean()
price_median = df['Price'].median()
price_std = df['Price'].std()
print(f'Price min: {price_min}')
print(f'Price max: {price_max}')
print(f'Price mean: {price_mean:.2f}')
print(f'Price median: {price_median:.2f}')
print(f'Price std: {price_std:.2f}')

print('\n=== CORRELATION WITH PRICE ===')
numeric_cols = df.select_dtypes(include=[np.number]).drop(columns=['Id'])
print(numeric_cols.corr()['Price'].sort_values(ascending=False))
