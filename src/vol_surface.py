import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from scipy.interpolate import griddata

def compute_smile(options_df, expiry_date):
    """Plots the volatility smile for a single expiry."""
    df = options_df[options_df['expiry'] == expiry_date].copy()
    
    fig = px.line(df, x='moneyness', y='calibrated_iv', color='option_type',
                 title=f"Volatility Smile — {expiry_date}",
                 labels={'moneyness': 'Moneyness (K/S)', 'calibrated_iv': 'Implied Volatility'},
                 markers=True)
    
    # Add vertical line for ATM
    fig.add_vline(x=1.0, line_dash="dash", line_color="gray", annotation_text="ATM")
    
    fig.update_layout(plot_bgcolor='white')
    return fig

def compute_term_structure(options_df):
    """Plots average IV of ATM options across expiries."""
    # Filter for near-ATM options
    atm_df = options_df[(options_df['moneyness'] >= 0.97) & (options_df['moneyness'] <= 1.03)]
    
    term_struct = atm_df.groupby('time_to_expiry_years')['calibrated_iv'].mean().reset_index()
    
    fig = px.line(term_struct, x='time_to_expiry_years', y='calibrated_iv',
                 title="Volatility Term Structure (ATM Options)",
                 labels={'time_to_expiry_years': 'Time to Expiry (Years)', 'calibrated_iv': 'Avg Implied Vol'},
                 markers=True)
    
    fig.update_layout(plot_bgcolor='white')
    return fig

def compute_surface(options_df):
    """Creates a 3D volatility surface plot."""
    # Prepare data for interpolation
    x = options_df['moneyness'].values
    y = options_df['time_to_expiry_years'].values * 12 # in months
    z = options_df['calibrated_iv'].values
    
    # Create regular grid
    xi = np.linspace(x.min(), x.max(), 50)
    yi = np.linspace(y.min(), y.max(), 50)
    X, Y = np.meshgrid(xi, yi)
    
    # Interpolate
    Z = griddata((x, y), z, (X, Y), method='cubic')
    
    fig = go.Figure(data=[go.Surface(x=X, y=Y, z=Z, colorscale='Viridis')])
    
    fig.update_layout(title='3D Implied Volatility Surface',
                      scene=dict(
                          xaxis_title='Moneyness (K/S)',
                          yaxis_title='Time to Expiry (Months)',
                          zaxis_title='Implied Volatility'
                      ),
                      width=800, height=800)
    return fig

def validate_put_call_parity(options_df, S, r):
    """Validates put-call parity and plots deviations."""
    # Merge calls and puts on expiry and strike
    calls = options_df[options_df['option_type'] == 'call'][['expiry', 'strike', 'mid_price', 'time_to_expiry_years']]
    puts = options_df[options_df['option_type'] == 'put'][['expiry', 'strike', 'mid_price']]
    
    merged = pd.merge(calls, puts, on=['expiry', 'strike'], suffixes=('_call', '_put'))
    
    # call - put = S - K*exp(-rT)
    merged['lhs'] = merged['mid_price_call'] - merged['mid_price_put']
    merged['rhs'] = S - merged['strike'] * np.exp(-r * merged['time_to_expiry_years'])
    merged['deviation'] = merged['lhs'] - merged['rhs']
    
    fig = px.scatter(merged, x='strike', y='deviation', color='expiry',
                    title="Put-Call Parity Deviation",
                    labels={'strike': 'Strike Price', 'deviation': 'C - P - (S - K*exp(-rT))'})
    
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    fig.update_layout(plot_bgcolor='white')
    return fig
