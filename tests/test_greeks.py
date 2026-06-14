import unittest
import torch
from src.greeks import compute_greeks

class TestGreeks(unittest.TestCase):
    def test_greeks_values(self):
        # Known analytical Greeks for S=100, K=100, T=1, r=0.05, sigma=0.2
        # Delta ~ 0.6368
        # Gamma ~ 0.0187
        # Vega ~ 37.52 (Quoted per 100%, so 0.3752 per 1%)
        
        greeks = compute_greeks(100, 100, 1, 0.05, 0.2, 'call')
        
        self.assertAlmostEqual(greeks['Delta'], 0.6368, places=3)
        self.assertAlmostEqual(greeks['Gamma'], 0.0187, places=3)
        # Vega scale in config is 0.01
        self.assertAlmostEqual(greeks['Vega'], 0.3752, places=3)

if __name__ == '__main__':
    unittest.main()
