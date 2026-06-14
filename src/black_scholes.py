import torch

def normal_cdf(x):
    """
    Standard normal cumulative distribution function implemented in PyTorch.
    
    N(x) = 0.5 * (1 + erf(x / sqrt(2)))
    
    We use torch.erf because it is a differentiable operation, allowing 
    gradients to flow through the CDF during backpropagation.
    """
    return 0.5 * (1.0 + torch.erf(x / torch.sqrt(torch.tensor(2.0, device=x.device))))

def bs_call_price(S, K, T, r, sigma):
    """
    Black-Scholes European Call Option Pricing Formula.
    
    Arguments are expected to be PyTorch tensors.
    """
    # Numerical stability guards: prevent T=0 or sigma=0 from causing NaNs in d1/d2
    sigma = torch.clamp(sigma, min=1e-6)
    T = torch.clamp(T, min=1e-6)
    
    d1 = (torch.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * torch.sqrt(T))
    d2 = d1 - sigma * torch.sqrt(T)
    
    price = S * normal_cdf(d1) - K * torch.exp(-r * T) * normal_cdf(d2)
    return price

def bs_put_price(S, K, T, r, sigma):
    """
    Black-Scholes European Put Option Pricing Formula.
    
    Implemented via put-call parity: P = C - S + K*exp(-rT)
    Alternatively, one could use: K * exp(-rT) * N(-d2) - S * N(-d1)
    """
    call = bs_call_price(S, K, T, r, sigma)
    put = call - S + K * torch.exp(-r * T)
    return put

def bs_price(S, K, T, r, sigma, option_type='call'):
    """
    Unified pricing function that dispatches to call or put based on option_type.
    """
    if option_type.lower() == 'call':
        return bs_call_price(S, K, T, r, sigma)
    elif option_type.lower() == 'put':
        return bs_put_price(S, K, T, r, sigma)
    else:
        raise ValueError("option_type must be 'call' or 'put'")
