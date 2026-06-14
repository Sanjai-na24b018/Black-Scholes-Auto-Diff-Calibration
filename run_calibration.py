import os
import time
import pandas as pd
import config
from src.data_loader import fetch_options_data, fetch_spot_price, fetch_risk_free_rate, print_data_summary
from src.calibration import calibrate_iv_batch, calibrate_iv_newton_raphson, compute_validation_metrics

def main():
    t0 = time.time()
    
    # Ensure directories exist
    os.makedirs(config.RAW_DATA_DIR, exist_ok=True)
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    os.makedirs(config.VOL_SURFACE_PLOTS_DIR, exist_ok=True)

    # 1. Fetch Data
    spot_price = fetch_spot_price(config.TICKER)
    r = fetch_risk_free_rate()
    options_df = fetch_options_data(config.TICKER, config.MIN_VOLUME, config.MONEYNESS_RANGE)
    
    print_data_summary(options_df, spot_price, r)
    
    # Add spot and rate to DF for vectorized calibration
    options_df['S'] = spot_price
    options_df['r'] = r
    
    # 2. Run Auto-Diff Calibration
    print("Starting Auto-Diff IV Calibration...")
    t_start = time.time()
    options_df = calibrate_iv_batch(options_df, spot_price, r)
    t_ad = time.time() - t_start
    print(f"Auto-Diff Calibration complete in {t_ad:.2f}s")
    
    # 3. Run Newton-Raphson Calibration (Baseline)
    print("Starting Newton-Raphson Baseline Calibration...")
    t_start = time.time()
    options_df['nr_iv'] = options_df.apply(
        lambda row: calibrate_iv_newton_raphson(
            row['mid_price'], row['S'], row['strike'], row['time_to_expiry_years'], row['r'], row['option_type']
        ), axis=1
    )
    t_nr = time.time() - t_start
    print(f"Newton-Raphson Calibration complete in {t_nr:.2f}s")
    
    # 4. Compute Metrics
    metrics = compute_validation_metrics(options_df)
    print("\n" + "="*40)
    print("CALIBRATION ACCURACY")
    print("="*40)
    for k, v in metrics.items():
        print(f"{k:20s}: {v:.6f}")
    print("="*40)
    
    # 5. Save Results
    options_df.to_csv(config.CALIBRATION_RESULTS_PATH, index=False)
    print(f"\nResults saved to {config.CALIBRATION_RESULTS_PATH}")
    
    elapsed = time.time() - t0
    print(f"\nPipeline complete in {elapsed:.2f}s")

if __name__ == "__main__":
    main()
