import torch
from src.black_scholes import bs_price
import config

def compute_greeks(S, K, T, r, sigma, option_type='call'):
    """
    Computes option Greeks using PyTorch automatic differentiation.
    
    Auto-diff is architecturally superior to manual derivation because it 
    computes exact gradients by applying the chain rule across the computational 
    graph. This means we only need the pricing formula, and all partial 
    derivatives come for free.
    """
    # Ensure inputs are tensors with gradients enabled where needed
    S = torch.tensor(float(S), requires_grad=True)
    T = torch.tensor(float(T), requires_grad=True)
    r = torch.tensor(float(r), requires_grad=True)
    sigma = torch.tensor(float(sigma), requires_grad=True)
    K = torch.tensor(float(K))
    
    price = bs_price(S, K, T, r, sigma, option_type)
    
    # Delta: dPrice / dS
    # We use create_graph=True because Gamma requires second-order derivative
    delta = torch.autograd.grad(price, S, create_graph=True)[0]
    
    # Gamma: d^2Price / dS^2 (Derivative of Delta w.r.t S)
    gamma = torch.autograd.grad(delta, S)[0]
    
    # Vega: dPrice / dsigma
    # Quoted per 1% change in volatility
    vega = torch.autograd.grad(price, sigma)[0] * config.VEGA_SCALE
    
    # Theta: dPrice / dT
    # Note: dPrice/dT is usually negative (time decay). Quoted per calendar day.
    theta = torch.autograd.grad(price, T)[0] * config.THETA_SCALE
    
    # Rho: dPrice / dr
    # Quoted per 1% change in interest rate
    rho = torch.autograd.grad(price, r)[0] * config.RHO_SCALE
    
    return {
        "Delta": delta.item(),
        "Gamma": gamma.item(),
        "Vega": vega.item(),
        "Theta": theta.item(),
        "Rho": rho.item(),
        "Price": price.item()
    }
