# Predicting hypotension during surgery

Handcrafted arterial-pressure features that predict sustained hypotension from 20 seconds of waveform data.

Course project by Osman Yiğit Kandemir for Medical Monitoring & Sensor Data, University of Augsburg, September 2026. **Ranked 2nd in the course on the instructors' hidden test set.**

## Task

The input is a 20-second window of surgical waveforms from [VitalDB](https://vitaldb.net), sampled at 250 Hz. After a 60-second gap, the model predicts whether the 2-second moving average of arterial pressure stays below 65 mmHg throughout the target window.

The course fixed the training pipeline: median imputation, standardization and logistic regression. The work was therefore in the features.

## Results

| Evaluation | AUROC | AUPRC | Brier skill score |
|---|---:|---:|---:|
| Baseline (4 features), validation | 0.987 | 0.537 | 0.325 |
| Final model (29 features), validation | 0.990 | **0.620** | 0.421 |
| Final model, my independent test on 72 other VitalDB patients | 0.984 | 0.501 | 0.371 |

![Precision-recall curve on the validation set](results/validation/precision_recall_curve.png)

AUPRC is the main metric because only about 2% of windows are positive. My independent test is separate from the instructors' hidden test.

## Features

All 29 final features come from the arterial pressure signal.

| Group | Count | What it captures |
|---|---:|---|
| Pressure level | 4 | Overall and recent pressure |
| Pressure dynamics | 4 | Trends, rebound and fluctuation |
| Low-pressure persistence | 2 | Time spent below 65 mmHg |
| Pulse morphology | 4 | Pulse amplitude and its change, diastolic change, pulse rate |
| Nonlinear pressure basis | 4 | Lets a linear model use nonlinear pressure effects |
| Low-pressure interactions | 3 | Pressure changes when pressure is already low |
| Beat-wise mean pressure | 8 | Level, trend and variability over complete heartbeats |

I also tested ECG, PPG, CO2 and frequency features. Once the arterial features were in place, PPG, CO2 and frequency features did not improve AUPRC. Removing all features tied to the 65 mmHg threshold lowered it from 0.620 to 0.514. Every experiment is in [experiment_history.csv](results/experiment_history.csv).

## Limitations

- The validation set has only 33 positive windows, from 6 surgeries, and was used to compare feature sets. Its scores are likely optimistic.
- The independent test comes from the same database, so it does not show how the model performs at other hospitals.
- New and ongoing hypotensive episodes were not evaluated separately on the validation set.

## Usage

```python
import numpy as np
from features_comp import prepare_data

# (windows, 5000 samples, 5 channels); channel 0 is arterial pressure
X = prepare_data(np.load("windows.npy"))  # (windows, 29)
```

Install the dependencies with `pip install -r requirements.txt`. The course's data loading and training code is not included.

See the [slides](presentation.pdf) for the full presentation.
