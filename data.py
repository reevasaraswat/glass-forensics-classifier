import argparse
from ucimlrepo import fetch_ucirepo

# Original glass types -> the 4 forensic sources
SOURCE_MAP = {
    1: "building window",
    2: "building window",
    3: "car window",
    7: "headlamp",
    6: "tableware",
}
CONTAINER_TYPE = 5


def load_glass(keep_containers=False):
    glass = fetch_ucirepo(id=42)
    X = glass.data.features.copy()
    y_raw = glass.data.targets.iloc[:, 0]

    # Drop an ID column if one is present (it would leak into the model)
    X = X.drop(columns=["Id_number", "ID", "id"], errors="ignore")

    print("Class counts BEFORE mapping (original types):")
    print(y_raw.value_counts().sort_index().to_string())

    mapping = dict(SOURCE_MAP)
    if keep_containers:
        mapping[CONTAINER_TYPE] = "container"

    y = y_raw.map(mapping)
    keep = y.notna()          # types not in the mapping (containers) get dropped
    X, y = X[keep], y[keep]

    print("\nClass counts AFTER mapping (sources):")
    print(y.value_counts().to_string())
    print(f"\nTotal samples kept: {len(y)}")
    return X, y


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep-containers", action="store_true",
                        help="keep container glass as a fifth class")
    args = parser.parse_args()
    load_glass(keep_containers=args.keep_containers)
