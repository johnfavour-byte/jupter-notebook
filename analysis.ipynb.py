# Task 1: Load and Explore the Dataset
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# Load dataset from sklearn
try:
    iris = load_iris(as_frame=True)
    df = iris.frame  # Convert to Pandas DataFrame
    print("Dataset loaded successfully!\n")
except FileNotFoundError:
    print("Error: File not found.")
except Exception as e:
    print("Error loading dataset:", e)

# Display first few rows
print("First 5 rows of the dataset:")
print(df.head())

# Check structure (data types and missing values)
print("\nDataset info:")
print(df.info())

print("\nMissing values in each column:")
print(df.isnull().sum())

# Clean dataset (Iris has no missing values, but let's demonstrate)
df = df.dropna()  # alternatively, df.fillna(value, inplace=True)

# -------------------------
# Task 2: Basic Data Analysis

# Basic statistics
print("\nBasic Statistics:")
print(df.describe())

# Grouping: Mean values of numerical features by species
grouped = df.groupby("target").mean()
print("\nMean values grouped by species:")
print(grouped)

# Map target numbers to species names for clarity
df["species"] = df["target"].map(dict(enumerate(iris.target_names)))

print("\nPatterns or Findings:")
print("- Setosa tends to have smaller petal length and width.")
print("- Virginica generally has the largest sepal length and petal size.")
print("- Versicolor is in between the two groups.")

# -------------------------
# Task 3: Data Visualization

# 1. Line chart (not very common for Iris, but we can show petal length trend across samples)
plt.figure(figsize=(8,5))
plt.plot(df.index, df["petal length (cm)"], label="Petal Length")
plt.title("Line Chart of Petal Length Across Samples")
plt.xlabel("Sample Index")
plt.ylabel("Petal Length (cm)")
plt.legend()
plt.show()

# 2. Bar chart: Average petal length per species
plt.figure(figsize=(8,5))
sns.barplot(x="species", y="petal length (cm)", data=df, ci=None)
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")
plt.show()

# 3. Histogram of sepal length
plt.figure(figsize=(8,5))
plt.hist(df["sepal length (cm)"], bins=15, color="skyblue", edgecolor="black")
plt.title("Distribution of Sepal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter plot of sepal length vs petal length
plt.figure(figsize=(8,5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df)
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()
