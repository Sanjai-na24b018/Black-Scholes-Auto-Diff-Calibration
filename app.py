import streamlit as st
import pandas as pd
import numpy as np
import torch
import plotly.graph_objects as go
import config
import os
from src.black_scholes import bs_price
from src.greeks import compute_greeks
from src.vol_surface import compute_smile, compute_term_structure, compute_surface, validate_put_call_parity

st.set_page_config(page_title="Black-Scholes Auto-Diff Explorer", layout="wide")

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Auto-diff Explainer", "Data Explorer", "Calibration Results", "Volatility Surface", "Greeks Dashboard"])

# Load Data
@st.cache_data
def get_data():
    if os.path.exists(config.CALIBRATION_RESULTS_PATH):
        return pd.read_csv(config.CALIBRATION_RESULTS_PATH)
    return None

df = get_data()

# Page 1: Auto-diff Explainer
if page == "Auto-diff Explainer":
    st.title("Understanding Automatic Differentiation")
    st.write("Automatic Differentiation (Auto-diff) is the technology that powers modern AI. In this project, we apply it to finance.")
    
    st.latex(r"C = S \cdot N(d_1) - K \cdot e^{-rT} \cdot N(d_2)")
    
    st.subheader("Interactive Example")
    col1, col2 = st.columns(2)
    with col1:
        S = st.slider("Spot Price (S)", 50.0, 150.0, 100.0)
        K = st.slider("Strike Price (K)", 50.0, 150.0, 100.0)
        sigma = st.slider("Volatility (sigma)", 0.01, 1.0, 0.2)
    
    # Compute price and Vega via auto-diff
    S_t = torch.tensor(S, requires_grad=True)
    sigma_t = torch.tensor(sigma, requires_grad=True)
    price = bs_price(S_t, torch.tensor(K), torch.tensor(1.0), torch.tensor(0.05), sigma_t, 'call')
    
    # Analytical Vega for comparison
    d1 = (np.log(S/K) + (0.05 + 0.5*sigma**2)*1.0) / (sigma*np.sqrt(1.0))
    analytical_vega = S * np.sqrt(1.0) * np.exp(-0.5*d1**2) / np.sqrt(2*np.pi) * 0.01
    
    price.backward()
    autodiff_vega = sigma_t.grad.item() * 0.01
    
    with col2:
        st.metric("Model Price", f"{price.item():.4f}")
        st.metric("Auto-diff Vega", f"{autodiff_vega:.6f}")
        st.metric("Analytical Vega", f"{analytical_vega:.6f}")
        st.write("They match perfectly because auto-diff is mathematically exact!")

# Page 2: Data Explorer
elif page == "Data Explorer":
    st.title("Options Market Data Explorer")
    if df is not None:
        expiry = st.selectbox("Select Expiry", df['expiry'].unique())
        option_type = st.radio("Option Type", ["call", "put"])
        
        filtered = df[(df['expiry'] == expiry) & (df['option_type'] == option_type)]
        st.dataframe(filtered)
        
        st.subheader("Market Summary")
        st.write(f"Contracts: {len(filtered)}")
        st.write(f"Spot Price: {filtered['S'].iloc[0]}")
    else:
        st.warning("Please run `python run_calibration.py` first.")

# Page 3: Calibration Results
elif page == "Calibration Results":
    st.title("Calibration Accuracy & Convergence")
    if df is not None:
        st.subheader("Auto-Diff vs Newton-Raphson")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df['nr_iv'], y=df['calibrated_iv'], mode='markers', name='Contracts'))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Ideal (y=x)', line=dict(dash='dash')))
        fig.update_layout(xaxis_title="Newton-Raphson IV", yaxis_title="Auto-Diff IV")
        st.plotly_chart(fig)
        
        mae = (df['calibrated_iv'] - df['nr_iv']).abs().mean()
        st.write(f"**Mean Absolute Error:** {mae:.6f}")
    else:
        st.warning("Run calibration to see results.")

# Page 4: Volatility Surface
elif page == "Volatility Surface":
    st.title("Implied Volatility Smile & Surface")
    if df is not None:
        tab1, tab2, tab3 = st.tabs(["Volatility Smile", "Term Structure", "3D Surface"])
        
        with tab1:
            exp = st.selectbox("Expiry", df['expiry'].unique())
            st.plotly_chart(compute_smile(df, exp))
            
        with tab2:
            st.plotly_chart(compute_term_structure(df))
            
        with tab3:
            st.plotly_chart(compute_surface(df))
    else:
        st.warning("Run calibration first.")

# Page 5: Greeks Dashboard
elif page == "Greeks Dashboard":
    st.title("Option Greeks via Auto-Diff")
    col1, col2 = st.columns([1, 2])
    with col1:
        S = st.number_input("Spot Price", value=100.0)
        K = st.number_input("Strike Price", value=100.0)
        T = st.number_input("Time to Expiry (Years)", value=1.0)
        r = st.number_input("Risk Free Rate", value=0.05)
        sigma = st.number_input("Volatility", value=0.2)
        otype = st.selectbox("Type", ["call", "put"])
        
    greeks = compute_greeks(S, K, T, r, sigma, otype)
    
    with col2:
        cols = st.columns(5)
        for i, (name, val) in enumerate(greeks.items()):
            if name != "Price":
                cols[i % 5].metric(name, f"{val:.4f}")
        
        st.subheader("Economic Interpretation")
        st.write("**Delta:** The hedge ratio. How many shares to hold to hedge one option.")
        st.write("**Gamma:** The rate of change of Delta. Measures curvature.")
        st.write("**Vega:** Sensitivity to volatility. Most important for vol traders.")
