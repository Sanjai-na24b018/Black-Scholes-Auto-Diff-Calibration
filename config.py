import os

# Market data
TICKER = "AAPL"
MIN_VOLUME = 10
MONEYNESS_RANGE = (0.7, 1.3)
# 3-month T-bill rate — update periodically
# Source: FRED DTB3
RISK_FREE_RATE = 0.053 

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
OUTPUT_DIR = os.path.join(DATA_DIR, "output")
VOL_SURFACE_PLOTS_DIR = os.path.join(OUTPUT_DIR, "vol_surface_plots")

OPTIONS_CACHE_PATH = os.path.join(RAW_DATA_DIR, "options_chain.csv")
CALIBRATION_RESULTS_PATH = os.path.join(OUTPUT_DIR, "calibration_results.csv")

# Calibration hyperparameters
INITIAL_SIGMA = 0.2
SIGMA_MIN = 0.001
SIGMA_MAX = 5.0
LEARNING_RATE = 0.01
N_ITERATIONS = 1000
CONVERGENCE_TOL = 1e-8
LAMBDA_REG = 0.0 

# Validation thresholds
MAX_ACCEPTABLE_MAE = 0.001
MIN_ACCEPTABLE_CORRELATION = 0.999

# Greeks convention
VEGA_SCALE = 0.01 # per 1% vol change
THETA_SCALE = 1/365 # per calendar day
RHO_SCALE = 0.01 # per 1% rate change

# FRED
FRED_SERIES_RISKFREE = "DTB3"
