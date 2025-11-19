---

# Predicting Jet Engine Problems Before They Happen

This project is an AI tool that predicts when a jet engine will need maintenance **before** it fails.
It uses real NASA data to help prevent breakdowns, save money, and keep flights safe.

**[Launch Dashboard](https://predictivemaintenance-industry.streamlit.app/)**

**[Watch Demo](https://youtu.be/j2kfLIAS0PY)**

---

## Why This Matters

Most maintenance is done on a schedule or after something breaks.
That’s wasteful and risky.

**Predictive maintenance** uses data to see problems early.
By knowing an engine’s **Remaining Useful Life (RUL)**, you can fix it at the right time.

---

## How It Works

| Step                   | What Happens                                                            | Result                                  |
| ---------------------- | ----------------------------------------------------------------------- | --------------------------------------- |
| 1️⃣ Learn from history | Reads past engine data and finds patterns that lead to failure.         | Knows what “wear and tear” looks like.  |
| 2️⃣ Train the model    | Uses **XGBoost** to connect small sensor changes to remaining lifespan. | A model that can predict future health. |
| 3️⃣ Make predictions   | Runs in an interactive dashboard.                                       | See RUL for any engine at any time.     |

---

## The Model

* **Type:** XGBoost (fast, accurate)
* **Inputs:** 14 sensors + 3 operating settings
  (e.g., temperature, pressure, speed)
* **Method:** Looks at recent sensor trends (last 5 cycles), not just one reading
* **Target:** Remaining Useful Life (in cycles)

---

## Model Accuracy

* **RMSE:** \[Value] cycles → average prediction error
* **MAE:** \[Value] cycles → average difference from actual
* **Within ±30 cycles:** \[Value]% → shows predictions close to real failures

---

## Dashboard Features

1. View accuracy results
2. Pick an engine to inspect
3. Slide through time to see predictions
4. Color-coded RUL gauge:

   * Green: >100 cycles
   * Amber: 30–100 cycles
   * Red: <30 cycles
5. Compare prediction to real RUL
6. See sensor trends
7. View top sensors affecting prediction

---

## Where It Can Be Used

* Real-time monitoring for aircraft or factories
* Automatic alerts when RUL is low
* Overnight fleet analysis

---

<details>
<summary><b>Developer Setup</b></summary>

```bash
# 1. Setup environment (optional)
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 2. Install packages
pip install -r src/requirements.txt

# 3. Prepare data & train model
# New modular CLI (recommended):
PYTHONPATH=src python -m predictive_maintenance.data.preprocess --dataset FD001

# Or use the convenience wrapper:
./preprocess_cli.sh --dataset FD001

# Or use legacy script for backward compatibility:
python src/preprocess.py

# Train the model
python src/train.py

# 4. Start dashboard
streamlit run src/app.py
```

---

**Preprocessing CLI Examples**

```bash
# Process single dataset with defaults
PYTHONPATH=src python -m predictive_maintenance.data.preprocess --dataset FD001

# Process multiple datasets
PYTHONPATH=src python -m predictive_maintenance.data.preprocess --dataset FD001 FD002 FD003

# Custom RUL cap and output directory
PYTHONPATH=src python -m predictive_maintenance.data.preprocess --dataset FD001 --rul-cap 130 --output data/custom

# View all options
PYTHONPATH=src python -m predictive_maintenance.data.preprocess --help
```

📖 **[View Complete Preprocessing Guide](PREPROCESSING.md)** for detailed documentation and examples.

---

**Folder Structure**

```
Predictive Maintenance/
├── data/
│   ├── train_FD00X.txt        # Raw training data
│   ├── test_FD00X.txt         # Raw test data
│   ├── RUL_FD00X.txt          # Ground truth RUL
│   └── processed/
│       └── FD001/             # Dataset-specific outputs
│           ├── train.csv      # Processed training data
│           ├── test.csv       # Processed test data
│           └── metadata.json  # Preprocessing metadata
├── models/                    # Trained model artifacts
├── src/
│   ├── predictive_maintenance/
│   │   ├── data/
│   │   │   └── preprocess.py  # Modular preprocessing
│   │   └── __init__.py
│   ├── preprocess.py          # Legacy wrapper (deprecated)
│   ├── train.py
│   ├── app.py
│   └── requirements.txt
└── README.md
```

**Dataset:** NASA CMAPSS FD001–FD004 (multiple operating conditions and fault modes)
**More info:** [NASA PCoE Data](https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/)

</details>

---
