import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE

# Load dataset
df = pd.read_csv("data/raw/synthetic_diabetes.csv")

# Separate features and target
X = df.drop("diabetes", axis=1)
y = df["diabetes"]

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Save original training and testing datasets
train_data = X_train.copy()
train_data["diabetes"] = y_train

test_data = X_test.copy()
test_data["diabetes"] = y_test

train_data.to_csv("data/processed/train.csv", index=False)
test_data.to_csv("data/processed/test.csv", index=False)

# Apply Min-Max Scaling
scaler = MinMaxScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

X_train_scaled = pd.DataFrame(
    X_train_scaled,
    columns=X.columns
)

X_test_scaled = pd.DataFrame(
    X_test_scaled,
    columns=X.columns
)

# Save scaled datasets
train_scaled = X_train_scaled.copy()
train_scaled["diabetes"] = y_train.reset_index(drop=True)

test_scaled = X_test_scaled.copy()
test_scaled["diabetes"] = y_test.reset_index(drop=True)

train_scaled.to_csv("data/processed/train_scaled.csv", index=False)
test_scaled.to_csv("data/processed/test_scaled.csv", index=False)

# Apply SMOTE only to training data
print("Class distribution before SMOTE:")
print(y_train.value_counts())

smote = SMOTE(random_state=42)

X_train_balanced, y_train_balanced = smote.fit_resample(
    X_train_scaled,
    y_train.reset_index(drop=True)
)

# Save balanced training dataset
train_balanced = pd.DataFrame(
    X_train_balanced,
    columns=X.columns
)

train_balanced["diabetes"] = y_train_balanced.to_numpy()

train_balanced.to_csv(
    "data/processed/train_balanced.csv",
    index=False
)

# Display results
print("\nClass distribution after SMOTE:")
print(y_train_balanced.value_counts())

print("\nBalanced Training Shape:", train_balanced.shape)
print("Testing Shape:", test_scaled.shape)

print("\nTesting Class Distribution (unchanged):")
print(test_data["diabetes"].value_counts())

print("\nAll preprocessing datasets saved successfully!")
