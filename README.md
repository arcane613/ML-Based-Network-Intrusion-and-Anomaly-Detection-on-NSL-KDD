# ML-Based Network Intrusion and Anomaly Detection (NSL-KDD)

Compares three supervised classifiers (Logistic Regression, Decision Tree,
Random Forest) with an unsupervised Isolation Forest, trained on normal
traffic only, for detecting network attacks.

## Dataset
NSL-KDD: 125,973 training and 22,544 test connections, 41 features
(122 after one-hot encoding), with labels for normal traffic and four attack
families (DoS, Probe, R2L, U2R). The test file contains 17 attack types that
never appear in training, which allows testing detection of unseen attacks.

## Results on the test file (binary: normal vs attack)

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.917 | 0.624 | 0.743 | 0.781 |
| Decision Tree | 0.965 | 0.647 | 0.774 | 0.808 |
| Random Forest | 0.968 | 0.612 | 0.750 | 0.961 |
| Isolation Forest | 0.937 | 0.674 | 0.784 | 0.940 |

Recall on attack types never seen in training: Random Forest 23.4%,
Isolation Forest 62.2%. All models detected under 10% of R2L attacks.

## Project structure
```
scripts/nslkdd_ids_project.py     main pipeline: preprocessing, models, evaluation
scripts/nslkdd_visualisation.py   dataset charts
results/                          result tables (CSV)
charts/                           model evaluation charts
eda_charts/                       dataset exploration charts
data/                             notes on the dataset files
```

## How to run
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```
Copy `KDDTrain.csv` and `KDDTest.csv` into `scripts/`, then:
```bash
cd scripts
python nslkdd_ids_project.py
python nslkdd_visualisation.py
```

## Limitations
- NSL-KDD derives from 1999 traffic and does not represent modern networks.
- The Isolation Forest contamination value (0.05) was not tuned, and the
  supervised models use default settings and thresholds.
- Results come from a single random seed and offline evaluation only.
- U2R has only 52 training examples, so conclusions about it are weak.

## References
- Tavallaee et al. (2009). A detailed analysis of the KDD CUP 99 data set.
- Sharafaldin, Lashkari and Ghorbani (2018). Toward generating a new
  intrusion detection dataset and intrusion traffic characterization.
- Rosay et al. (2022). Network intrusion detection: a comprehensive analysis
  of CIC-IDS2017.
