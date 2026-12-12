# Forensic Glass Source Classifier

A random forest that predicts the source of a glass shard (building window, car window, headlamp or tableware) from its refractive index and elemental composition. Built on the UCI Glass Identification dataset (214 samples from the USA Forensic Science Service).

## Forensic use case

Glass broken at a crime scene can link a suspect to a place, for example window glass found on clothing. Labs measure the refractive index (RI) and the weight percent of 8 elements (Na, Mg, Al, Si, K, Ca, Ba, Fe). A model that predicts the likely source from those 9 numbers can support, not replace, an examiner's judgement.

## Class mapping

| Original type | Source used here | Samples |
|---|---|---|
| 1 (float) and 2 (non-float) building window | building window | 146 |
| 3 vehicle window | car window | 17 |
| 7 headlamp | headlamp | 29 |
| 6 tableware | tableware | 9 |
| 5 containers | dropped | 13 |

Containers are dropped by default, leaving 201 samples. Run with `--keep-containers` to keep them as a fifth class. The ID column is dropped so it cannot leak into the model.

## The imbalance problem

Building windows are 73% of the data and tableware is only 4%. A model that always answers "building window" scores 72.6% accuracy while being useless, so accuracy alone is misleading. This project reports macro F1 (each class counts equally) and per-class precision and recall. The forest uses `class_weight="balanced"`.

## Method

- Random forest, 500 trees, `class_weight="balanced"`.
- Stratified 5-fold cross-validation repeated 5 times (25 folds), because 201 samples is too few for a single split.
- Baselines: always predict the most common class, and logistic regression on scaled features.
- Scaling is inside a scikit-learn Pipeline, so it is fit on training folds only (no leakage).

## Results (mean +/- std over 25 folds)

| Model | Accuracy | Macro F1 |
|---|---|---|
| Majority-class baseline | 0.726 +/- 0.003 | 0.210 +/- 0.000 |
| Logistic regression | 0.861 +/- 0.026 | 0.656 +/- 0.065 |
| Random forest | 0.878 +/- 0.028 | 0.700 +/- 0.061 |

The random forest clearly beats the baseline. Its edge over logistic regression (0.700 vs 0.656 macro F1) is smaller than the fold-to-fold spread, so with this little data it should not be oversold.

Random forest per-class results (all folds pooled):

| Class | Precision | Recall | Support |
|---|---|---|---|
| building window | 0.869 | 0.979 | 730 |
| car window | 0.467 | 0.082 | 85 |
| headlamp | 0.984 | 0.841 | 145 |
| tableware | 0.884 | 0.844 | 45 |

## Main finding: car windows

Car windows are the weak point. Of 85 car window test cases, 78 were predicted as building window and only 7 were correct (recall 0.08). Car and float building glass are made by similar processes, so their chemistry overlaps, and there are only 17 car window samples to learn from. Almost every error in every class goes to building window, the largest class. In casework, wrongly calling a car window "building window" could break a real link, so recall on this class matters more than overall accuracy. Ideas for improvement: more car window samples, a tuned decision threshold, or oversampling inside the cross-validation folds.

## Feature importance

Permutation importance (drop in macro F1 when a feature is shuffled) ranks Mg, K, Ba and Na highest. RI is moderate, and Ca, Fe, Si and Al are near zero. The error bars are wide because each test fold is small, and correlated features can mask each other, so the ranking is approximate. No ID column appears, so there is no leakage.

## How to run (Windows PowerShell)

    python -m venv venv
    venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python train.py
    python fit_final.py
    python predict.py 1.52101 13.64 4.49 1.10 71.78 0.06 8.75 0.00 0.00

Inputs for `predict.py` are, in order: RI Na Mg Al Si K Ca Ba Fe. It prints the predicted source with its probability (the share of trees voting for it).

## Files

- `data.py` loads the data and maps the classes
- `train.py` cross-validation, results table, confusion matrix, feature importance
- `fit_final.py` trains the final model on all samples
- `predict.py` predicts the source of a new shard

## Limitations

Only 201 samples, 9 for tableware and 17 for car window. Scores vary between folds. The dataset is from the 1980s, so modern glass may differ. Predicted probabilities are vote shares and are not calibrated.
## Credits and data

- Dataset: Glass Identification, B. German (1987), UCI Machine Learning Repository, https://doi.org/10.24432/C5WW2P (https://archive.ics.uci.edu/dataset/42/glass+identification). Original data from the USA Forensic Science Service.
- Built as a learning project, with help from an AI assistant for code and explanations.

For learning only. This is not a forensic tool, and its results are not evidence.
