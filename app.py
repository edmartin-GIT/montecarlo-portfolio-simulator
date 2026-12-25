import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from scipy import stats

st.set_page_config(page_title="Monte Carlo Portfolio Simulator", layout="wide")

st.title("Monte Carlo Portfolio Risk Simulator")
st.caption("Analyze portfolio risk using Monte Carlo simulation with real market data")

# --- Sidebar: Portfolio Configuration ---
with st.sidebar:
    st.header("Portfolio Configuration")

    st.subheader("Tickers & Weights")
    num_assets = st.number_input("Number of assets", min_value=1, max_value=10, value=3)

    tickers = []
    weights = []
    default_tickers = ["AAPL", "MSFT", "TSLA"]
    default_weights = [0.4, 0.4, 0.2]

    for i in range(num_assets):
        col1, col2 = st.columns([1, 1])
        with col1:
            t = st.text_input(
                f"Ticker {i+1}",
                value=default_tickers[i] if i < len(default_tickers) else "",
                key=f"ticker_{i}",
            ).strip().upper()
            tickers.append(t)
        with col2:
            w = st.number_input(
                f"Weight {i+1}",
                min_value=0.0,
                max_value=1.0,
                value=default_weights[i] if i < len(default_weights) else round(1.0 / num_assets, 2),
                step=0.05,
                format="%.2f",
                key=f"weight_{i}",
            )
            weights.append(w)

    weight_sum = sum(weights)
    if not np.isclose(weight_sum, 1.0):
        st.warning(f"Weights sum to {weight_sum:.2f} — they must sum to 1.0")

    st.divider()
    st.subheader("Simulation Parameters")

    initial_investment = st.number_input(
        "Initial Investment ($)", min_value=100, value=10000, step=1000
    )
    days_to_simulate = st.slider(
        "Trading days to simulate", min_value=21, max_value=1260, value=252, step=21,
        help="252 trading days ~ 1 year"
    )
    num_simulations = st.select_slider(
        "Number of simulations",
        options=[1000, 2500, 5000, 10000, 25000, 50000],
        value=10000,
    )
    lookback_years = st.slider(
        "Historical data lookback (years)", min_value=1, max_value=10, value=5
    )
    confidence_level = st.slider(
        "VaR confidence level (%)", min_value=1, max_value=10, value=5,
        help="Percentage for Value at Risk calculation"
    )

    st.divider()
    run_simulation = st.button("Run Simulation", type="primary", use_container_width=True)

# --- Main Area ---
if run_simulation:
    # Validation
    # Keep each weight attached to its ticker; repeated tickers are combined
    weight_by_ticker = {}
    for t, w in zip(tickers, weights):
        if t:
            weight_by_ticker[t] = weight_by_ticker.get(t, 0.0) + w
    tickers_clean = list(weight_by_ticker)
    weights_arr = np.array(list(weight_by_ticker.values()))

    if len(tickers_clean) == 0:
        st.error("Enter at least one ticker.")
        st.stop()
    if not np.isclose(weights_arr.sum(), 1.0):
        st.error(f"Weights must sum to 1.0 (currently {weights_arr.sum():.2f}).")
        st.stop()

    # Download data
    with st.spinner("Downloading market data..."):
        end_date = datetime.now()
        start_date = end_date - timedelta(days=lookback_years * 365)
        try:
            data = yf.download(tickers_clean, start=start_date, end=end_date, progress=False)
            if isinstance(data.columns, pd.MultiIndex):
                data = data["Adj Close"] if "Adj Close" in data.columns.get_level_values(0) else data["Close"]
            if isinstance(data, pd.Series):
                data = data.to_frame(name=tickers_clean[0])
        except Exception as e:
            st.error(f"Failed to download data: {e}")
            st.stop()

        if data.empty or data.shape[0] < 30:
            st.error("Not enough data retrieved. Check your tickers.")
            st.stop()

        # Drop tickers with all NaN
        data = data.dropna(axis=1, how="all")
        missing = set(tickers_clean) - set(data.columns)
        if missing:
            st.warning(f"Could not find data for: {', '.join(missing)}. Proceeding with available tickers.")
            tickers_clean = [t for t in tickers_clean if t in data.columns]
            weights_arr = np.array([weight_by_ticker[t] for t in tickers_clean])
            if weights_arr.sum() <= 0:
                st.error("None of the tickers with a weight above 0 returned data.")
                st.stop()
            weights_arr = weights_arr / weights_arr.sum()  # renormalize

        # yfinance returns columns alphabetically; match the order of weights_arr
        data = data[tickers_clean]

    returns = data.pct_change().dropna()

    # Portfolio statistics
    mean_returns = returns.mean()
    cov_matrix = returns.cov()
    portfolio_return = np.dot(weights_arr, mean_returns)
    portfolio_volatility = np.sqrt(np.dot(weights_arr.T, np.dot(cov_matrix, weights_arr)))

    # Show portfolio info
    st.subheader("Portfolio Overview")
    info_cols = st.columns(len(tickers_clean))
    for i, ticker in enumerate(tickers_clean):
        with info_cols[i]:
            ann_ret = mean_returns[ticker] * 252 * 100
            ann_vol = returns[ticker].std() * np.sqrt(252) * 100
            st.metric(
                f"{ticker} ({weights_arr[i]*100:.0f}%)",
                f"{ann_ret:.1f}% ann. return",
                f"{ann_vol:.1f}% volatility",
                delta_color="off",
            )

    col_pr, col_pv = st.columns(2)
    with col_pr:
        st.metric("Portfolio Expected Daily Return", f"{portfolio_return*100:.4f}%")
    with col_pv:
        st.metric("Portfolio Daily Volatility", f"{portfolio_volatility*100:.4f}%")

    # Run simulation
    with st.spinner(f"Running {num_simulations:,} simulations..."):
        # float32 and in-place steps cut peak memory on the largest run by more than half
        price_paths = np.random.default_rng().standard_normal(
            (days_to_simulate, num_simulations), dtype=np.float32
        )
        price_paths *= portfolio_volatility
        price_paths += portfolio_return
        np.cumsum(price_paths, axis=0, out=price_paths)
        np.exp(price_paths, out=price_paths)
        price_paths *= initial_investment

    final_values = price_paths[-1, :].astype(np.float64)

    # Key metrics
    st.divider()
    st.subheader("Key Results")
    var_pct = confidence_level / 100
    var_value = np.percentile(final_values, var_pct * 100)
    cvar_value = final_values[final_values <= var_value].mean() if (final_values <= var_value).any() else var_value
    prob_profit = (final_values > initial_investment).sum() / num_simulations * 100

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        exp_val = final_values.mean()
        st.metric(
            "Expected Value",
            f"${exp_val:,.0f}",
            f"{((exp_val - initial_investment) / initial_investment * 100):.1f}%",
        )
    with m2:
        med_val = np.median(final_values)
        st.metric(
            "Median Value",
            f"${med_val:,.0f}",
            f"{((med_val - initial_investment) / initial_investment * 100):.1f}%",
        )
    with m3:
        st.metric(
            f"{confidence_level}% VaR",
            f"${var_value:,.0f}",
            f"-${initial_investment - var_value:,.0f}",
            delta_color="inverse",
        )
    with m4:
        st.metric("Probability of Profit", f"{prob_profit:.1f}%")

    # --- Charts ---
    st.divider()
    st.subheader("Simulation Results")

    tab1, tab2, tab3, tab4 = st.tabs([
        "Simulation Paths", "Percentile Bands", "Distribution", "Risk Dashboard"
    ])

    days_axis = np.arange(1, days_to_simulate + 1)

    with tab1:
        fig = go.Figure()
        sample_idx = np.random.choice(num_simulations, min(200, num_simulations), replace=False)
        for idx in sample_idx:
            fig.add_trace(go.Scatter(
                x=days_axis, y=price_paths[:, idx],
                mode="lines", line=dict(width=0.5, color="rgba(0,191,165,0.15)"),
                showlegend=False, hoverinfo="skip",
            ))
        fig.add_hline(y=initial_investment, line_dash="dash", line_color="#FF7043",
                       annotation_text=f"Initial: ${initial_investment:,}")
        fig.update_layout(
            title="Sample Simulation Paths",
            xaxis_title="Trading Days", yaxis_title="Portfolio Value ($)",
            height=500,
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        fig = go.Figure()
        percentiles_list = [5, 10, 25, 50, 75, 90, 95]
        colors = {5: "red", 10: "orangered", 25: "#FF7043", 50: "#FFC107",
                  75: "#00BFA5", 90: "lightgreen", 95: "green"}
        for p in percentiles_list:
            pct_vals = np.percentile(price_paths, p, axis=1)
            fig.add_trace(go.Scatter(
                x=days_axis, y=pct_vals, mode="lines",
                name=f"{p}th percentile",
                line=dict(width=2, color=colors[p]),
            ))
        fig.add_hline(y=initial_investment, line_dash="dash", line_color="gray",
                       annotation_text="Initial Investment")
        fig.update_layout(
            title="Portfolio Value Percentiles Over Time",
            xaxis_title="Trading Days", yaxis_title="Portfolio Value ($)",
            height=500,
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        fig = make_subplots(rows=1, cols=2,
                            subplot_titles=("Final Portfolio Values", "Return Distribution (%)"))

        fig.add_trace(go.Histogram(
            x=final_values, nbinsx=60, marker_color="#00BFA5", opacity=0.7, name="Final Values",
        ), row=1, col=1)
        fig.add_vline(x=initial_investment, line_dash="dash", line_color="#FF7043", row=1, col=1)
        fig.add_vline(x=med_val, line_dash="solid", line_color="#FFC107", row=1, col=1)

        returns_pct = (final_values - initial_investment) / initial_investment * 100
        fig.add_trace(go.Histogram(
            x=returns_pct, nbinsx=60, marker_color="#FF7043", opacity=0.7, name="Returns %",
        ), row=1, col=2)
        fig.add_vline(x=0, line_dash="dash", line_color="black", row=1, col=2)

        fig.update_layout(height=450, showlegend=False)
        fig.update_xaxes(title_text="Portfolio Value ($)", row=1, col=1)
        fig.update_xaxes(title_text="Return (%)", row=1, col=2)
        st.plotly_chart(fig, use_container_width=True)

    with tab4:
        col_left, col_right = st.columns(2)

        with col_left:
            # Risk metrics bar chart
            metrics = {
                f"CVaR (worst {confidence_level}%)": cvar_value,
                f"{confidence_level}% VaR": var_value,
                "Median": med_val,
                "Expected": exp_val,
                "95th Percentile": np.percentile(final_values, 95),
            }
            fig = go.Figure(go.Bar(
                y=list(metrics.keys()),
                x=list(metrics.values()),
                orientation="h",
                marker_color=["darkred", "red", "#FFC107", "#FFC107", "green"],
                text=[f"${v:,.0f}" for v in metrics.values()],
                textposition="outside",
            ))
            fig.add_vline(x=initial_investment, line_dash="dash", line_color="black",
                           annotation_text="Initial")
            fig.update_layout(title="Key Risk Metrics", height=350, xaxis_title="Portfolio Value ($)")
            st.plotly_chart(fig, use_container_width=True)

        with col_right:
            # Cumulative probability
            sorted_vals = np.sort(final_values)
            cum_prob = np.arange(1, len(sorted_vals) + 1) / len(sorted_vals) * 100
            fig = go.Figure(go.Scatter(
                x=sorted_vals, y=cum_prob, mode="lines",
                line=dict(width=2, color="#00BFA5"),
            ))
            fig.add_vline(x=initial_investment, line_dash="dash", line_color="#FF7043",
                           annotation_text="Initial")
            fig.add_hline(y=50, line_dash="dot", line_color="gray")
            fig.update_layout(
                title="Cumulative Probability Distribution",
                xaxis_title="Portfolio Value ($)", yaxis_title="Probability (%)",
                height=350,
            )
            st.plotly_chart(fig, use_container_width=True)

    # --- Scenario Probability Table ---
    st.divider()
    st.subheader("Scenario Probability Table")

    scenarios = [
        ("Catastrophic Loss (>50%)", final_values < initial_investment * 0.5),
        ("Significant Loss (20-50%)", (final_values >= initial_investment * 0.5) & (final_values < initial_investment * 0.8)),
        ("Moderate Loss (0-20%)", (final_values >= initial_investment * 0.8) & (final_values < initial_investment)),
        ("Moderate Gain (0-20%)", (final_values >= initial_investment) & (final_values < initial_investment * 1.2)),
        ("Good Gain (20-50%)", (final_values >= initial_investment * 1.2) & (final_values < initial_investment * 1.5)),
        ("Excellent Gain (50-100%)", (final_values >= initial_investment * 1.5) & (final_values < initial_investment * 2)),
        ("Exceptional Gain (>100%)", final_values >= initial_investment * 2),
    ]

    scenario_data = []
    for label, mask in scenarios:
        prob = mask.sum() / num_simulations * 100
        avg_val = final_values[mask].mean() if mask.any() else 0
        scenario_data.append({
            "Scenario": label,
            "Probability": f"{prob:.2f}%",
            "Avg Portfolio Value": f"${avg_val:,.0f}" if mask.any() else "N/A",
        })

    st.dataframe(pd.DataFrame(scenario_data), use_container_width=True, hide_index=True)

    # --- Correlation Matrix ---
    if len(tickers_clean) > 1:
        st.divider()
        st.subheader("Asset Correlation Matrix")
        corr = returns[tickers_clean].corr()
        fig = go.Figure(data=go.Heatmap(
            z=corr.values,
            x=corr.columns.tolist(),
            y=corr.index.tolist(),
            colorscale="RdYlGn",
            zmid=0,
            text=np.round(corr.values, 2),
            texttemplate="%{text}",
            textfont={"size": 14},
        ))
        fig.update_layout(title="Correlation Matrix", height=400, width=500)
        st.plotly_chart(fig)

    # --- Decision Summary ---
    st.divider()
    st.subheader("Decision Summary")

    prob_double = (final_values > initial_investment * 2).sum() / num_simulations * 100
    prob_loss50 = (final_values < initial_investment * 0.5).sum() / num_simulations * 100
    expected_return_pct = (exp_val - initial_investment) / initial_investment * 100

    summary_text = f"""
| Metric | Value |
|--------|-------|
| **Portfolio** | {', '.join([f'{t} ({w*100:.0f}%)' for t, w in zip(tickers_clean, weights_arr)])} |
| **Initial Investment** | ${initial_investment:,} |
| **Time Horizon** | {days_to_simulate} trading days (~{days_to_simulate/252:.1f} years) |
| **Expected Final Value** | ${exp_val:,.0f} |
| **Median Final Value** | ${med_val:,.0f} |
| **Expected Return** | {expected_return_pct:.1f}% |
| **{confidence_level}% VaR** | ${var_value:,.0f} (potential loss: ${initial_investment - var_value:,.0f}) |
| **CVaR (worst {confidence_level}%)** | ${cvar_value:,.0f} |
| **90% Confidence Interval** | ${np.percentile(final_values, 5):,.0f} to ${np.percentile(final_values, 95):,.0f} |
| **Probability of Profit** | {prob_profit:.1f}% |
| **Probability of 50%+ Loss** | {prob_loss50:.1f}% |
| **Probability of Doubling** | {prob_double:.1f}% |
"""
    st.markdown(summary_text)

else:
    st.info("Configure your portfolio in the sidebar and click **Run Simulation** to begin.")
