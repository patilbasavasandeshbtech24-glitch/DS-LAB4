import pandas as pd
import numpy as np
from scipy import stats

t_data = pd.read_csv(r"C:\Users\patil\Downloads\t_test_data.csv")
salaries_t = t_data['Salary']
mu = 50000  
n_t = len(salaries_t)

t_stat, p_val_two_t = stats.ttest_1samp(salaries_t, mu)


p_val_one_t = stats.t.cdf(t_stat, df=n_t-1)

print("=== T-test Results (n = 10) ===")
print(f"Sample Mean = {salaries_t.mean():.2f}")
print(f"T-statistic = {t_stat:.4f}")
print(f"P-value (two-tailed) = {p_val_two_t:.4f}")
print(f"P-value (one-tailed, μ < 50000) = {p_val_one_t:.4f}")
print()


z_data = pd.read_csv(r"C:\Users\patil\Downloads\z_test_data.csv")
salaries_z = z_data['Salary']
sigma = 2500
n = len(salaries_z)
x_bar = salaries_z.mean()

z_stat = (x_bar - mu) / (sigma / np.sqrt(n))

p_val_two_z = 2 * (1 - stats.norm.cdf(abs(z_stat)))


p_val_one_z = 1 - stats.norm.cdf(z_stat)

print("=== Z-test Results (n = 30, σ known) ===")
print(f"Sample Mean = {x_bar:.2f}")
print(f"Z-statistic = {z_stat:.4f}")
print(f"P-value (two-tailed) = {p_val_two_z:.4f}")
print(f"P-value (one-tailed, μ > 50000) = {p_val_one_z:.4f}")
