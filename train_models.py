import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, classification_report
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

DATA = "student_performance.csv"
df = pd.read_csv(DATA)

features = [
    "study_hours_per_day", "attendance_percent", "previous_exam_score",
    "assignment_score", "sleep_hours", "internet_access",
    "extracurricular_activity"
]

X = df[features]
y_reg = df["final_exam_score"]
y_cls = df["pass"]

X_train, X_test, y_train_reg, y_test_reg = train_test_split(
    X, y_reg, test_size=0.2, random_state=42
)
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X, y_cls, test_size=0.2, random_state=42, stratify=y_cls
)

reg_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])
reg_model.fit(X_train, y_train_reg)
pred = reg_model.predict(X_test)

print("Regression Results")
print("MAE:", round(mean_absolute_error(y_test_reg, pred), 3))
print("RMSE:", round(mean_squared_error(y_test_reg, pred) ** 0.5, 3))
print("R2:", round(r2_score(y_test_reg, pred), 3))

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ]),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42)
}

best_name, best_model, best_acc = None, None, -1
for name, model in models.items():
    model.fit(X_train_c, y_train_c)
    p = model.predict(X_test_c)
    acc = accuracy_score(y_test_c, p)
    print(f"{name}: {acc:.3f}")
    if acc > best_acc:
        best_name, best_model, best_acc = name, model, acc

print("Best classification model:", best_name)
print(classification_report(y_test_c, best_model.predict(X_test_c)))

joblib.dump(reg_model, "score_model.joblib")
joblib.dump(best_model, "pass_model.joblib")
joblib.dump(features, "features.joblib")
print("Saved score_model.joblib, pass_model.joblib and features.joblib")
