import joblib
from sklearn.ensemble import RandomForestClassifier
from data import load_glass

X, y = load_glass()

model = RandomForestClassifier(
    n_estimators=500, class_weight="balanced", random_state=42)
model.fit(X, y)

joblib.dump({"model": model, "features": list(X.columns)}, "glass_model.joblib")
print("Saved glass_model.joblib")