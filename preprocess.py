import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("anemia.csv")


# Convert Gender to numeric
df["Gender"] = df["Gender"].map({"m":1, "f":0})

# ------------------------
# Data Cleaning
# ------------------------

print("Null values:\n", df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())

df = df.drop_duplicates()

# Fill missing numeric values
df = df.fillna(df.mean(numeric_only=True))

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset Info:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

# ------------------------
# Histogram
# ------------------------

df.hist(figsize=(12,8), bins=20)
plt.suptitle("Distribution of Blood Parameters")
plt.show()

# ------------------------
# Boxplot
# ------------------------

plt.figure(figsize=(10,6))
sns.boxplot(data=df.drop("Decision_Class", axis=1))
plt.title("Boxplot of Blood Features")
plt.xticks(rotation=45)
plt.show()

# ------------------------
# Correlation Heatmap
# ------------------------

plt.figure(figsize=(8,6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Between Features")
plt.show()

# ------------------------
# Scatter plot
# ------------------------

plt.figure(figsize=(6,5))
sns.scatterplot(x="Hb", y="MCV", hue="Decision_Class", data=df)
plt.title("Hemoglobin vs MCV")
plt.show()

# ------------------------
# Count plot
# ------------------------

plt.figure(figsize=(5,4))
sns.countplot(x="Decision_Class", data=df)
plt.title("Anemia Distribution")
plt.show()

# ------------------------
# Pie chart
# ------------------------

df["Decision_Class"].value_counts().plot.pie(
    autopct="%1.1f%%",
    figsize=(5,5),
    title="Anemia Percentage"
)
plt.ylabel("")
plt.show()

# ------------------------
# Bar graph of feature means
# ------------------------

df.drop("Decision_Class", axis=1).mean().plot(kind="bar", figsize=(8,5))
plt.title("Average Blood Parameter Values")
plt.ylabel("Mean Value")
plt.show()