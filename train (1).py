# %% Load and clean
import json, joblib, os
import pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
df = pd.read_csv(URL)
print(df.shape, "duplicates:", df.duplicated().sum())
display_rows = df.head(); print(display_rows)
df.info(); print(df.describe())
data = df.drop(columns="customerID")  # ID does not help prediction
# Blank TotalCharges belong to new customers (tenure 0), so use 0
data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce").fillna(0)
data["Churn"] = data["Churn"].map({"No": 0, "Yes": 1})  # target as numbers

# %% Charts (EDA)
sns.countplot(data=data, x="Churn"); plt.title("Stayed (0) vs Left (1)"); plt.show()
for col in ["Contract", "InternetService", "PaymentMethod"]:
    sns.barplot(data=data, y=col, x="Churn", errorbar=None); plt.title("Churn rate by " + col); plt.show()
for col in ["tenure", "MonthlyCharges"]:
    sns.boxplot(data=data, x="Churn", y=col); plt.show()
sns.heatmap(data.corr(numeric_only=True), annot=True, fmt=".2f"); plt.show()

# %% Split and preprocess
X, y = data.drop(columns="Churn"), data["Churn"]
# 80/20 split; stratify keeps the same share of churners in both parts
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
numbers = ["tenure", "MonthlyCharges", "TotalCharges"]
categories = [c for c in X.columns if c not in numbers]
prep = ColumnTransformer([("num", StandardScaler(), numbers),  # scale numbers
    ("cat", OneHotEncoder(handle_unknown="ignore"), categories)])  # text to 0/1

# %% Compare models with 5-fold cross-validation (training data only)
models = {
 "Logistic (balanced)": LogisticRegression(max_iter=1000, class_weight="balanced"),
 "Logistic (plain)": LogisticRegression(max_iter=1000),
 "Decision Tree": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42),
 "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced", random_state=42),
 "Gradient Boosting": GradientBoostingClassifier(random_state=42),
}
cv = StratifiedKFold(5, shuffle=True, random_state=42)
names = ["accuracy", "precision", "recall", "f1"]
comparison = {}
for name, algorithm in models.items():
    pipe = Pipeline([("prep", prep), ("model", algorithm)])  # prevents leakage
    s = cross_validate(pipe, X_train, y_train, cv=cv, scoring=names)
    comparison[name] = {m: round(float(s["test_" + m].mean()), 3) for m in names}
print(pd.DataFrame(comparison).T)

# %% Final test of the chosen model
# Balanced Logistic Regression: high recall (finds more leavers) and easy to explain
model = Pipeline([("prep", prep), ("model", models["Logistic (balanced)"])])
model.fit(X_train, y_train)
pred = model.predict(X_test)
test = {"accuracy": accuracy_score(y_test, pred), "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred), "f1": f1_score(y_test, pred)}
test = {k: round(float(v), 3) for k, v in test.items()}
matrix = confusion_matrix(y_test, pred)  # rows: actual, columns: predicted
print(test); print(classification_report(y_test, pred))
sns.heatmap(matrix, annot=True, fmt="d"); plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.show()

# %% Save the model and the numbers shown on the website
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/model.joblib")  # saves preprocessing + model together
rates = {c: (data.groupby(c)["Churn"].mean() * 100).round(1).to_dict()
         for c in ["Contract", "InternetService", "PaymentMethod"]}
options = {c: sorted(X[c].unique().tolist()) for c in categories}
with open("model/metrics.json", "w") as f:
    json.dump({"test": test, "matrix": matrix.tolist(), "comparison": comparison,
               "rates": rates, "options": options}, f)
