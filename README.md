# EV Battery Health Prediction

End-to-end machine learning pipeline on the [NASA Li-ion Battery Dataset](https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/#battery) to predict **battery State of Health (remaining capacity in Ah)** and **forecast future voltage discharge curves** using ensemble learning and a Seq2Seq LSTM.

* **Test Performance:** `0.0160 Ah` RMSE using a weighted voting ensemble (`Random Forest` + `Extra Trees` + `XGBoost`)
* **Stack:** Python, scikit-learn, XGBoost, Keras/TensorFlow, pandas, NumPy, Conda

---

## Key Components

### 1. Remaining Capacity Prediction (State of Health)
Predicts remaining battery capacity (`Ah`) from discharge-cycle voltage and temperature profiles across 11 NASA Li-ion cells (rated 2 Ah, discharged at 2A across 24°C and 4°C ambient conditions).

* **Feature Engineering (`feature_extraction.ipynb`):** Extracted 5 discharge-cycle features (time to max temperature, max temperature, rate of temperature rise, time to drop below 3V, initial voltage slope). Feature importance showed **time to drop below 3V (75%)** and **time to max temperature (24%)** dominate predictions.
* **Data Prep & Modeling (`model_building.ipynb`):** Filtered anomalies with Isolation Forest, applied a stratified `60:20:20` train/validation/test split by battery cycle count, and benchmarked 8 regressors using 5-fold CV (RMSE).
* **Final Ensemble:** Tuned **Random Forest**, **Extra Trees**, and **XGBoost**, then combined them into an optimized weighted voting regressor (`best_voting.pkl`).

| Metric | Result |
|---|---|
| Dataset Size | ~1,000 discharge cycles |
| Validation Strategy | Stratified 60:20:20 split + 5-fold CV |
| Final Model | Weighted Voting Ensemble (RF + Extra Trees + XGBoost) |
| **Test RMSE** | **0.0160 Ah** (consistent with train/val — low overfitting) |

![Battery #5 Discharging Voltage](Image/voltage_B0005.png?raw=true)
![Battery #5 Discharging Temperature](Image/temp_B0005.png?raw=true)

**Predicted vs. Actual Capacity (`evaluation.ipynb`)**
![Battery #5 Results](Image/result_B0005.png?raw=true)
![Battery #7 Results](Image/result_B0007.png?raw=true)
![Battery #55 Results](Image/result_B0055.png?raw=true)
![Battery #56 Results](Image/result_B0056.png?raw=true)

---

### 2. Future Discharging Curve Forecasting (Seq2Seq LSTM)
Sequence-to-sequence LSTM built in Keras that forecasts the next **50 discharge voltage curves** given **10 historical cycles** (trained on batteries B0005, B0006, and B0007).

![Actual vs Predicted Discharging Curves](Image/weights_1_dim230.png?raw=true)

---

## Quick Start

Core libraries: Python, scikit-learn, XGBoost, Keras/TensorFlow, pandas, NumPy. Dependencies are defined in `environment.yml` (Conda).

```bash
# 1. Create and activate environment
conda env create -f environment.yml
conda activate batteryenv

# 2. Train the ensemble (generates best_voting.pkl and scaler.pkl)
# Run model_building.ipynb

# 3. Predict capacity for a random battery/cycle
python make_prediction.py

# 4. Forecast discharge curves
cd discharge_curve_prediction
python display_results.py -b 1 -s 90
```

`display_results.py` arguments: `-b` battery index `0`–`2` (B0005, B0006, B0007), `-s` starting cycle `0`–`107`.

## Repository Structure

```text
EV-Battery-Health-Prediction/
├── feature_extraction.ipynb   # Discharge-cycle feature engineering
├── model_building.ipynb       # Benchmarking, tuning, voting ensemble
├── evaluation.ipynb           # Test-set evaluation and plots
├── make_prediction.py         # Capacity prediction demo
├── discharge_curve_prediction/ # Seq2Seq LSTM curve forecasting
├── modules/                   # Shared helper modules
├── Data/                      # NASA battery dataset
├── processed_csv/             # Processed cycle data
├── Image/                     # Result figures
└── environment.yml            # Conda environment
```

## Citation

B. Saha and K. Goebel (2007). "Battery Data Set", NASA Ames Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA.
