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
python src/preprocess.py
python src/train.py

# 4. Start dashboard
streamlit run src/app.py
```

---

**Folder Structure**

```
Predictive Maintenance/
├── data/               # Data files
├── models/             # Trained model and scaler
├── src/
│   ├── preprocess.py        # Data preprocessing
│   ├── feature_engineering.py  # Shared feature engineering
│   ├── train.py             # Model training
│   ├── app.py               # Streamlit dashboard (optimized)
│   └── requirements.txt
├── PERFORMANCE_IMPROVEMENTS.md  # Caching & optimization details
└── README.md
```

**Dataset:** NASA CMAPSS FD001 (single condition, single fault)
**More info:** [NASA PCoE Data](https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/)

</details>

---

## ⚡ Performance Optimizations

The Streamlit dashboard has been optimized for **instant interactions** and **sub-second response times**:

### Key Improvements

* **Precomputation**: All engine-cycle features and predictions computed at startup (~5s one-time cost)
* **Smart Caching**: Model artifacts, data, and predictions cached with 1-hour TTL using `@st.cache_resource` and `@st.cache_data`
* **No Repeated I/O**: Feature names and model artifacts loaded once and injected, not re-read on every interaction
* **Instant Lookups**: Slider interactions use O(1) dictionary lookups instead of recalculating rolling features

### Performance Metrics

| Metric | Before | After | Improvement |
|--------|--------|-------|-------------|
| Slider interaction | 15ms | <0.1ms | **1500x faster** |
| Response time | Variable | <150ms | **Sub-second** |
| File I/O per interaction | Multiple | Zero | **100% eliminated** |
| Rolling calculations | Every time | Once at startup | **Cached** |

### User Experience

* ⚙️ Progress bar during initial feature precomputation
* ⚡ Real-time latency metrics displayed in sidebar
* 🎯 Toast notifications with cache timing stats
* ✅ Target: <500ms response time (actual: <150ms)

See [PERFORMANCE_IMPROVEMENTS.md](PERFORMANCE_IMPROVEMENTS.md) for detailed technical documentation.

---
