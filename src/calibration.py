import torch
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from src.black_scholes import bs_price
import config
from tqdm import tqdm

def calibrate_iv_single(market_price, S, K, T, r, option_type='call', 
                        lr=config.LEARNING_RATE, 
                        n_iterations=config.N_ITERATIONS, 
                        convergence_tol=config.CONVERGENCE_TOL):
    """
    Calibrates implied volatility for a single contract using gradient descent.
    """
    S = torch.tensor(float(S))
    K = torch.tensor(float(K))
    T = torch.tensor(float(T))
    r = torch.tensor(float(r))
    target = torch.tensor(float(market_price))
    
    # Initialize sigma as a learnable parameter
    sigma = torch.tensor(config.INITIAL_SIGMA, requires_grad=True)
    optimizer = torch.optim.Adam([sigma], lr=lr)
    
    history = []
    
    for i in range(n_iterations):
        optimizer.zero_grad()
        
        price = bs_price(S, K, T, r, sigma, option_type)
        loss = (price - target)**2
        
        loss.backward()
        optimizer.step()
        
        # Clamp sigma to keep it in a valid range
        with torch.no_grad():
            sigma.clamp_(min=config.SIGMA_MIN, max=config.SIGMA_MAX)
            
        history.append((i, sigma.item(), loss.item()))
        
        if loss.item() < convergence_tol:
            break
            
    return sigma.item(), i + 1, loss.item(), history

def calibrate_iv_batch(options_df, S, r, 
                       lr=config.LEARNING_RATE, 
                       n_iterations=config.N_ITERATIONS, 
                       convergence_tol=config.CONVERGENCE_TOL):
    """
    Calibrates implied volatility for all contracts in a DataFrame using 
    vectorized PyTorch operations. This is much faster than row-by-row iteration.
    """
    N = len(options_df)
    S_v = torch.tensor(options_df['S'].values.astype(np.float32))
    K_v = torch.tensor(options_df['strike'].values.astype(np.float32))
    T_v = torch.tensor(options_df['time_to_expiry_years'].values.astype(np.float32))
    r_v = torch.tensor(np.full(N, r, dtype=np.float32))
    target_v = torch.tensor(options_df['mid_price'].values.astype(np.float32))
    
    # Vectorized initialization
    sigma_v = torch.full((N,), config.INITIAL_SIGMA, requires_grad=True)
    optimizer = torch.optim.Adam([sigma_v], lr=lr)
    
    # We need to handle call/put types. Since we can't easily branch in a 
    # vector, we'll separate them or use a mask. For simplicity here, 
    # we'll use a mask logic or just pass the type column if we implement 
    # vectorized bs_price.
    
    # Let's assume bs_price supports tensors
    option_types = options_df['option_type'].values
    
    # For the vectorized loop, we use a simple squared error loss sum
    for i in tqdm(range(n_iterations), desc="Calibrating Batch IV"):
        optimizer.zero_grad()
        
        # Dispatch to vectorized pricing (assuming bs_price handles tensors)
        # We need a masked price calculation to handle mixed call/puts
        from src.black_scholes import bs_call_price, bs_put_price
        
        # This is a bit tricky for mixed types in pure torch without custom kernels,
        # so we calculate both and mask.
        prices_call = bs_call_price(S_v, K_v, T_v, r_v, sigma_v)
        prices_put = bs_put_price(S_v, K_v, T_v, r_v, sigma_v)
        
        is_call = torch.tensor((option_types == 'call').astype(np.float32))
        prices = prices_call * is_call + prices_put * (1 - is_call)
        
        losses = (prices - target_v)**2
        total_loss = losses.sum()
        
        total_loss.backward()
        optimizer.step()
        
        with torch.no_grad():
            sigma_v.clamp_(min=config.SIGMA_MIN, max=config.SIGMA_MAX)
            
        if total_loss.item() / N < convergence_tol:
            break
            
    options_df['calibrated_iv'] = sigma_v.detach().numpy()
    options_df['final_loss'] = losses.detach().numpy()
    options_df['iterations_to_converge'] = i + 1
    
    return options_df

def calibrate_iv_newton_raphson(market_price, S, K, T, r, option_type='call'):
    """
    Industry standard baseline using Brent's method (numerical root finding).
    """
    from src.black_scholes import bs_price
    
    def objective(sigma):
        # We need a float wrapper for bs_price
        S_t = torch.tensor(float(S))
        K_t = torch.tensor(float(K))
        T_t = torch.tensor(float(T))
        r_t = torch.tensor(float(r))
        sigma_t = torch.tensor(float(sigma))
        return bs_price(S_t, K_t, T_t, r_t, sigma_t, option_type).item() - market_price

    try:
        # Brentq is more robust than pure Newton-Raphson
        iv = brentq(objective, 1e-6, 5.0, xtol=1e-8)
        return iv
    except ValueError:
        return np.nan

def compute_validation_metrics(df):
    """
    Computes accuracy metrics between auto-diff IV and Newton-Raphson IV.
    """
    df = df.dropna(subset=['calibrated_iv', 'nr_iv'])
    mae = (df['calibrated_iv'] - df['nr_iv']).abs().mean()
    correlation = df['calibrated_iv'].corr(df['nr_iv'])
    within_tol = (df['calibrated_iv'] - df['nr_iv']).abs() < 0.005
    pct_within = within_tol.mean()
    
    return {
        'MAE': mae,
        'Correlation': correlation,
        'Pct within 0.005': pct_within
    }
