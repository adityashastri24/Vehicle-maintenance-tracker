import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# 1. CSV load aur clean karein
dataset = pd.read_csv("n.csv")
dataset.columns = dataset.columns.str.strip()
dataset = dataset.drop_duplicates()

print("Loaded columns:", dataset.columns.tolist())
print("Shape:", dataset.shape)

# 2. Target aur ID column set karein
target_col = "Maintenance_Required"
drop_cols = [c for c in ["Vehicle_ID", target_col] if c in dataset.columns]

if target_col not in dataset.columns:
  raise KeyError(
      f"'{target_col}' nahi mila! Aapke paas yeh columns hain:"
      f" {dataset.columns.tolist()}"
  )

X = dataset.drop(columns=drop_cols)
y = dataset[target_col]

# 3. Categorical aur Numeric columns alag karein
categorical_columns = [
    c
    for c in ["Vehicle_Type", "Manufacturer_Category", "Fuel_Type"]
    if c in X.columns
]
numeric_columns = [c for c in X.columns if c not in categorical_columns]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=40, stratify=y
)

# 4. Preprocessing + Model Pipeline
numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_columns),
        ("cat", categorical_transformer, categorical_columns),
    ]
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=100,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ]
)

# 5. Train aur Evaluate karein
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

result = pd.DataFrame({
    "Actual Values": y_test.values,
    "Predicted Values": y_pred,
    "Maintenance Probability": y_prob,
})

print("\nPredictions:\n", result.head(10))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("ROC-AUC Score:", roc_auc_score(y_test, y_prob))
