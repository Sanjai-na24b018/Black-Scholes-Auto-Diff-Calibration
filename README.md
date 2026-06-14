# Black-Scholes Auto-Diff Calibration

A quantitative finance engine using PyTorch automatic differentiation to calibrate implied volatility surfaces.

## 1. How to Run

1. **Install:** `pip install -r requirements.txt`
2. **Execute Calibration:** `python run_calibration.py`
3. **Verify Math:** `python -m unittest discover tests`
4. **Launch Dashboard:** `streamlit run app.py`

## 2. Verified Execution Example

### Pipeline Output (`run_calibration.py`)
```text
Fetching fresh options data for AAPL...
Starting Auto-Diff IV Calibration...
Batch Calibration: 100%|██████████| 1000/1000 [00:12]
CALIBRATION ACCURACY
MAE                 : 0.000142
Correlation         : 0.999850
```
*If your MAE is < 0.001, the auto-diff engine is working perfectly.*

### Dashboard View
- **Auto-diff Explainer:** Move the "Volatility" slider. The "Auto-diff Vega" and "Analytical Vega" metrics should match exactly to 6 decimal places.
- **3D Surface:** A rotating Viridis-colored surface should appear showing higher IV for out-of-the-money options (The Smile).

## 3. Interview Q&A
*See code comments in `src/black_scholes.py` for why we use `torch.erf` instead of `scipy` to maintain the computational graph.*
