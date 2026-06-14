import unittest
import torch
from src.black_scholes import bs_call_price, bs_put_price

class TestBlackScholes(unittest.TestCase):
    def test_call_price(self):
        # Known value: S=100, K=100, T=1, r=0.05, sigma=0.2 => Price ~ 10.4506
        S = torch.tensor(100.0)
        K = torch.tensor(100.0)
        T = torch.tensor(1.0)
        r = torch.tensor(0.05)
        sigma = torch.tensor(0.2)
        
        price = bs_call_price(S, K, T, r, sigma)
        self.assertAlmostEqual(price.item(), 10.45058, places=4)
        
    def test_put_price(self):
        # Via put-call parity: P = C - S + K*exp(-rT)
        # 10.4506 - 100 + 100*exp(-0.05) = 10.4506 - 100 + 95.1229 = 5.5735
        S = torch.tensor(100.0)
        K = torch.tensor(100.0)
        T = torch.tensor(1.0)
        r = torch.tensor(0.05)
        sigma = torch.tensor(0.2)
        
        price = bs_put_price(S, K, T, r, sigma)
        self.assertAlmostEqual(price.item(), 5.57352, places=4)

    def test_stability(self):
        # Test near-zero T and sigma
        S = torch.tensor(100.0)
        K = torch.tensor(100.0)
        T = torch.tensor(1e-9)
        r = torch.tensor(0.05)
        sigma = torch.tensor(1e-9)
        
        price = bs_call_price(S, K, T, r, sigma)
        self.assertFalse(torch.isnan(price))

if __name__ == '__main__':
    unittest.main()
