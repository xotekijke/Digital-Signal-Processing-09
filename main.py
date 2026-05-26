import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statistics as stats

df = pd.read_csv('weather.csv')

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
exclude_cols = ['Rainfall', 'RISK_MM']
numeric_cols = [col for col in numeric_cols if col not in exclude_cols]

print("Analyzed numeric columns:", numeric_cols)

results = {}
for col in numeric_cols:
    data = df[col].dropna()
    if (data <= 0).any():
        print(f"Column '{col}' contains zeros or negative values - harmonic mean skipped.")
        harmonic = None
    else:
        harmonic = stats.harmonic_mean(data)
    results[col] = {
        'mean': stats.mean(data),
        'median': stats.median(data),
        'harmonic_mean': harmonic
    }

print("\n" + "="*70)
print(f"{'Column':<20} {'Mean':>12} {'Median':>12} {'Harmonic Mean':>20}")
print("-"*70)
for col, vals in results.items():
    h = f"{vals['harmonic_mean']:.4f}" if vals['harmonic_mean'] is not None else "impossible"
    print(f"{col:<20} {vals['mean']:12.4f} {vals['median']:12.4f} {h:>20}")

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
selected_cols = ['MinTemp', 'MaxTemp', 'Evaporation', 'Sunshine', 'WindGustSpeed', 'Humidity9am']
for ax, col in zip(axes.flat, selected_cols):
    if col in df.columns:
        ax.hist(df[col].dropna(), bins=30, edgecolor='black', alpha=0.7)
        ax.set_title(f'Histogram: {col}')
        ax.set_xlabel(col)
        ax.set_ylabel('Frequency')
plt.tight_layout()
plt.savefig('weather_histograms.png')
plt.show()

fig, ax = plt.subplots(figsize=(8, 6))
df[['MinTemp', 'MaxTemp']].boxplot(ax=ax)
ax.set_title('Box-plot of Minimum and Maximum Temperature')
ax.set_ylabel('Temperature (°C)')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.savefig('temperature_boxplot.png')
plt.show()

fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(df['Rainfall'], df['Humidity3pm'], alpha=0.5, c='green')
ax.set_xlabel('Rainfall (mm)')
ax.set_ylabel('Humidity at 3pm (%)')
ax.set_title('Relationship between Rainfall and Humidity')
plt.savefig('rainfall_vs_humidity.png')
plt.show()

plt.figure(figsize=(12, 5))
plt.plot(df.index, df['Temp3pm'], label='Temperature at 3pm', alpha=0.7)
plt.plot(df.index, df['Temp9am'], label='Temperature at 9am', alpha=0.7)
plt.xlabel('Observation Number')
plt.ylabel('Temperature (°C)')
plt.title('Daily Temperature Variation (9am vs 3pm)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.savefig('temperature_timeseries.png')
plt.show()