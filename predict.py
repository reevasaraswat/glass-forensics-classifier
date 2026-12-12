import argparse
import joblib
import pandas as pd

FEATURES = ["RI", "Na", "Mg", "Al", "Si", "K", "Ca", "Ba", "Fe"]

parser = argparse.ArgumentParser(
    description="Predict the source of a glass shard from 9 measurements.")
parser.add_argument("values", nargs=9, type=float, metavar=tuple(FEATURES),
                    help="RI Na Mg Al Si K Ca Ba Fe, in that order")
args = parser.parse_args()

bundle = joblib.load("glass_model.joblib")
model, features = bundle["model"], bundle["features"]

shard = pd.DataFrame([args.values], columns=features)
probs = model.predict_proba(shard)[0]

best = probs.argmax()
print(f"\nPredicted source: {model.classes_[best]}  (probability {probs[best]:.2f})")
print("\nAll classes:")
for cls, p in sorted(zip(model.classes_, probs), key=lambda t: -t[1]):
    print(f"  {cls:16s} {p:.2f}")
