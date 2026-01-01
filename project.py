#Task 1

import pandas as pd
df = pd.read_csv("healthcare-dataset-stroke-data.csv")
print(df.head(10).to_string())
#Task 2

#Droping duplicate
df = df.drop_duplicates()

#converting non-numeric to numeric
df["age"] = pd.to_numeric(df["age"], errors="coerce")
df["hypertension"] = pd.to_numeric(df["hypertension"], errors="coerce")
df["heart_disease"] = pd.to_numeric(df["heart_disease"], errors="coerce")
df["bmi"] = pd.to_numeric(df["bmi"], errors="coerce")
df["stroke"] = pd.to_numeric(df["stroke"], errors="coerce")
df["avg_glucose_level"] = pd.to_numeric(df["avg_glucose_level"], errors="coerce")

#Replaceing null values
bmi_median = df["bmi"].median()
age_median = df["age"].median()
avg_glucose_level_median = df["avg_glucose_level"].median()
stroke_mode = df["stroke"].mode()[0]
hypertension_mode = df["hypertension"].mode()[0]
heart_disease_mode = df["heart_disease"].mode()[0]
df["age"] = df["age"].fillna(age_median)
df["avg_glucose_level"] = df["avg_glucose_level"].fillna(avg_glucose_level_median)
df["stroke"] = df["stroke"].fillna(stroke_mode)
df["hypertension"] = df["hypertension"].fillna(hypertension_mode)
df["heart_disease"] = df["heart_disease"].fillna(heart_disease_mode)
df["bmi"] = df["bmi"].fillna(bmi_median)
print(df.isna().sum())
print(df.head(100).to_string())


#Task 3

import matplotlib.pyplot as plt

plt.figure(figsize=(12, 16))

# Overall title
plt.suptitle("Stroke Dataset: Feature Distributions", fontsize=12, fontweight="bold")

# 1
plt.subplot(4, 3, 1)
plt.hist(df["age"], bins=20)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")

# 2
plt.subplot(4, 3, 2)
plt.hist(df["avg_glucose_level"], bins=20)
plt.title("Average Glucose Level")
plt.xlabel("Avg Glucose Level")
plt.ylabel("Frequency")

# 3
plt.subplot(4, 3, 3)
plt.hist(df["bmi"], bins=20)
plt.title("BMI Distribution")
plt.xlabel("BMI")
plt.ylabel("Frequency")

# 4 (binary)
plt.subplot(4, 3, 4)
plt.hist(df["hypertension"], bins=2)
plt.title("Hypertension (0/1)")
plt.xlabel("Hypertension")
plt.ylabel("Count")

# 5 (binary)
plt.subplot(4, 3, 5)
plt.hist(df["heart_disease"], bins=2)
plt.title("Heart Disease (0/1)")
plt.xlabel("Heart Disease")
plt.ylabel("Count")

# 6 (binary)
plt.subplot(4, 3, 6)
plt.hist(df["stroke"], bins=2)
plt.title("Stroke (0/1)")
plt.xlabel("Stroke")
plt.ylabel("Count")

# 7 (categorical)
plt.subplot(4, 3, 7)
df["gender"].value_counts().plot(kind="bar")
plt.title("Gender Counts")
plt.xlabel("Gender")
plt.ylabel("Count")

# 8 (categorical)
plt.subplot(4, 3, 8)
df["ever_married"].value_counts().plot(kind="bar")
plt.title("Ever Married Counts")
plt.xlabel("Ever Married")
plt.ylabel("Count")

# 9 (categorical)
plt.subplot(4, 3, 9)
df["work_type"].value_counts().plot(kind="bar")
plt.title("Work Type Counts")
plt.xlabel("Work Type")
plt.ylabel("Count")

# 10 (categorical)
plt.subplot(4, 3, 10)
df["Residence_type"].value_counts().plot(kind="bar")
plt.title("Residence Type Counts")
plt.xlabel("Residence Type")
plt.ylabel("Count")

# 11 (categorical)
plt.subplot(4, 3, 11)
df["smoking_status"].value_counts().plot(kind="bar")
plt.title("Smoking Status Counts")
plt.xlabel("Smoking Status")
plt.ylabel("Count")

# Leave space for the overall title
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()
 

#Task 4: Scaling & Encodin
from sklearn.preprocessing import LabelEncoder, StandardScaler

le = LabelEncoder()
categorical_cols = ['gender', 'ever_married', 'work_type', 'Residence_type', 'smoking_status']
for col in categorical_cols:
    df[col] = le.fit_transform(df[col])

# Features (X) and Target (y)
X = df.drop(['stroke', 'id'], axis=1)
y = df['stroke']

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("Data Scaling & Encoding Done.")

#Task 5: train-Test split
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=3327)

print("Train-Test Split Done.")
print(f"Training Data Shape: {X_train.shape}")
print(f"Testing Data Shape: {X_test.shape}")