import pandas as pd
import numpy as np

# Load the CSV file (replace with your actual path)
data = pd.read_csv('aerox\\AA_0_1.csv')

# Drop the first two columns
data_numeric = data.iloc[:, 2:]  # This selects all rows and columns starting from the 3rd column onward

# Filter to only numeric columns for calculation
data_numeric = data_numeric.select_dtypes(include=[np.number])

# Prepare a dictionary to hold the results
results = {}

# Calculate statistics for each column
for column in data_numeric.columns:
    results[f'mean_{column}'] = data_numeric[column].mean()
    results[f'max_{column}'] = data_numeric[column].max()
    results[f'min_{column}'] = data_numeric[column].min()
    results[f'std_{column}'] = data_numeric[column].std()
    results[f'median_{column}'] = data_numeric[column].median()
    results[f'peak_to_peak_{column}'] = data_numeric[column].max() - data_numeric[column].min()
    results[f'signal_power_{column}'] = (data_numeric[column] ** 2).mean()
    results[f'signal_magnitude_area_{column}'] = data_numeric[column].abs().sum()
    results[f'signal_vector_magnitude_{column}'] = np.sqrt((data_numeric[column] ** 2).sum())
    results[f'peak_intensity_{column}'] = data_numeric[column].abs().max()

# Convert the results dictionary to a DataFrame
results_df = pd.DataFrame([results])

# Save the results to a new CSV file
results_df.to_csv('output_statistics.csv', index=False)

print("New file 'output_statistics.csv' created with calculated statistics in a single row.")