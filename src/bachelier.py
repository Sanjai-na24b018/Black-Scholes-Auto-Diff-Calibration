import torch

def bs_normal_cdf(x):
    """Normal CDF in PyTorch."""
    return 0.5 * (1.0 + torch.erf(x / torch.sqrt(torch.tensor(2.0))))

def bs_normal_pdf(x):
    """Normal PDF in PyTorch."""
    return torch.exp(-0.5 * x**2) / torch.sqrt(torch.tensor(2.0 * 3.141592653589793))

def bachelier_call_price(F, K, T, sigma_N):
    """
    Bachelier (Normal) Model Call Option Pricing Formula.
    
    C = (F - K) * N(d) + sigma_N * sqrt(T) * n(d)
    where d = (F - K) / (sigma_N * sqrt(T))
    """
    # Guards
    sigma_N = torch.clamp(sigma_N, min=1e-6)
    T = torch.clamp(T, min=1e-6)
    
    d = (F - K) / (sigma_N * torch.sqrt(T))
    
    price = (F - K) * bs_normal_cdf(d) + sigma_N * torch.sqrt(T) * bs_normal_pdf(d)
    return price

def bachelier_price(S, K, T, r, sigma_N, option_type='call'):
    """
    Unified Bachelier pricing function.
    F = S * exp(rT)
    """
    F = S * torch.exp(r * T)
    if option_type.lower() == 'call':
        return bachelier_call_price(F, K, T, sigma_N)
    else:
        # Put via put-call parity for Bachelier: C - P = (F - K) * exp(-rT) ? 
        # Actually for Bachelier usually C - P = (F - K) is the forward parity.
        call = bachelier_call_price(F, K, T, sigma_N)
        put = call - (F - K)
        return put
