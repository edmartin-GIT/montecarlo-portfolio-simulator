!pip install yfinance pandas numpy matplotlib seaborn scipy

#######  Import all necessary libraries
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from datetime import datetime, timedelta

#######   Download historical data for a sample portfolio (Apple, Microsoft, Tesla)
tickers = ['AAPL', 'MSFT', 'TSLA']
start_date = '2020-01-01'
end_date = datetime.now().strftime('%Y-%m-%d')
data = yf.download(tickers, start=start_date, end=end_date)['Adj Close']
print(data.head())
print(f"\nData shape: {data.shape}")
print(f"Date range: {data.index[0]} to {data.index[-1]}")

###########    Calculate daily percentage returns:
returns = data.pct_change().dropna()
print("Daily Returns Statistics:")
print(returns.describe())

############   Visualize the distribution of returns for one stock:
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.hist(returns['AAPL'], bins=50, alpha=0.7, color='#00BFA5', edgecolor='black')
plt.title('Apple Daily Returns Distribution')
plt.xlabel('Daily Return')
plt.ylabel('Frequency')
plt.subplot(1, 2, 2)
stats.probplot(returns['AAPL'], dist="norm", plot=plt)
plt.title('Q-Q Plot (Normal Distribution Test)')
plt.tight_layout()
plt.show()

#############   Test if returns follow a normal distribution:
stat, p_value = stats.shapiro(returns['AAPL'].sample(min(5000, len(returns))))
print(f"\nShapiro-Wilk Test for Normality:")
print(f"Test Statistic: {stat:.4f}")
print(f"P-value: {p_value:.4f}")
print(f"Normal Distribution: {'Yes' if p_value > 0.05 else 'No'}")

############   Calculate mean daily returns (expected return):
mean_returns = returns.mean()
print("Mean Daily Returns:")
print(mean_returns)
print(f"\nAnnualized Returns (approx 252 trading days):")
print(mean_returns * 252)
############   Calculate volatility (standard deviation):
volatility = returns.std()
print("\nDaily Volatility (Standard Deviation):")
print(volatility)
print(f"\nAnnualized Volatility:")
print(volatility * np.sqrt(252))
############  Calculate correlation matrix between assets:
correlation_matrix = returns.corr()
print("\nCorrelation Matrix:")
print(correlation_matrix)
sns.heatmap(correlation_matrix, annot=True, cmap='RdYlGn', center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Asset Correlation Matrix')
plt.show()

#########     Define portfolio weights (must sum to 1.0):
weights = np.array([0.4, 0.4, 0.2])
portfolio_names = dict(zip(tickers, weights))
print("Portfolio Allocation:")
for ticker, weight in portfolio_names.items():
    print(f"  {ticker}: {weight*100:.0f}%")
    
##########   Set initial investment and time horizon:
initial_investment = 10000
days_to_simulate = 252
num_simulations = 10000
print(f"\nSimulation Parameters:")
print(f"  Initial Investment: ${initial_investment:,.0f}")
print(f"  Time Horizon: {days_to_simulate} days (~1 year)")
print(f"  Number of Simulations: {num_simulations:,}")

##########    calculate portfolio level statistics 
portfolio_return = np.dot(weights, mean_returns)
portfolio_volatility = np.sqrt(np.dot(weights.T, np.dot(returns.cov(), weights)))
print(f"\nPortfolio Statistics:")
print(f"  Expected Daily Return: {portfolio_return:.4f} ({portfolio_return*252*100:.2f}% annualized)")
print(f"  Daily Volatility: {portfolio_volatility:.4f} ({portfolio_volatility*np.sqrt(252)*100:.2f}% annualized)")

##########  Create the core simulation functions
def run_monte_carlo_simulation(initial_investment, days, num_sims, portfolio_return, portfolio_volatility):
    simulation_results = np.zeros((days, num_sims))
    for sim in range(num_sims):
        daily_returns = np.random.normal(portfolio_return, portfolio_volatility, days)
        price_path = initial_investment * np.exp(np.cumsum(daily_returns))
        simulation_results[:, sim] = price_path
    return simulation_results
    
    #########   Run rthe simulations
    print("Running Monte Carlo simulation...")
simulation_results = run_monte_carlo_simulation(
    initial_investment,
    days_to_simulate,
    num_simulations,
    portfolio_return,
    portfolio_volatility
)
print(f"Simulation complete. Generated {num_simulations:,} scenarios.")
print(f"Results shape: {simulation_results.shape}")

############   Extract final portafolio Value 
final_values = simulation_results[-1, :]
print(f"\nFinal Portfolio Value Statistics:")
print(f"  Mean: ${final_values.mean():,.0f}")
print(f"  Median: ${np.median(final_values):,.0f}")
print(f"  Std Dev: ${final_values.std():,.0f}")
print(f"  Min: ${final_values.min():,.0f}")
print(f"  Max: ${final_values.max():,.0f}")

############    Plot a sample of simulation paths:
plt.figure(figsize=(14, 8))
plt.subplot(2, 2, 1)
sample_paths = np.random.choice(num_simulations, 100, replace=False)
for path in sample_paths:
    plt.plot(simulation_results[:, path], alpha=0.3, linewidth=0.5, color='#00BFA5')
plt.axhline(y=initial_investment, color='#FF7043', linestyle='--', linewidth=2, label='Initial Investment')
plt.title('Sample of 100 Simulation Paths')
plt.xlabel('Trading Days')
plt.ylabel('Portfolio Value ($)')
plt.legend()

##################     Show percentile bands:
plt.subplot(2, 2, 2)
percentiles = [10, 25, 50, 75, 90]
for p in percentiles:
    plt.plot(np.percentile(simulation_results, p, axis=1), label=f'{p}th percentile', linewidth=2)
plt.axhline(y=initial_investment, color='#FF7043', linestyle='--', linewidth=2, label='Initial Investment')
plt.title('Percentile Bands Over Time')
plt.xlabel('Trading Days')
plt.ylabel('Portfolio Value ($)')
plt.legend()
plt.grid(alpha=0.3)
################    Plot distribution of final values:
plt.subplot(2, 2, 3)
plt.hist(final_values, bins=50, alpha=0.7, color='#00BFA5', edgecolor='black')
plt.axvline(x=initial_investment, color='#FF7043', linestyle='--', linewidth=2, label='Initial Investment')
plt.axvline(x=np.median(final_values), color='#FFC107', linestyle='-', linewidth=2, label='Median Outcome')
plt.title('Distribution of Final Portfolio Values')
plt.xlabel('Final Portfolio Value ($)')
plt.ylabel('Frequency')
plt.legend()
###################   Show cumulative probability:
plt.subplot(2, 2, 4)
sorted_values = np.sort(final_values)
cumulative_prob = np.arange(1, len(sorted_values) + 1) / len(sorted_values)
plt.plot(sorted_values, cumulative_prob * 100, linewidth=2, color='#00BFA5')
plt.axvline(x=initial_investment, color='#FF7043', linestyle='--', linewidth=2, label='Initial Investment')
plt.axhline(y=50, color='#FFC107', linestyle='--', linewidth=1, alpha=0.5)
plt.title('Cumulative Probability Distribution')
plt.xlabel('Portfolio Value ($)')
plt.ylabel('Probability (%)')
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

######################   Calculate Value at Risk (VaR):
confidence_level = 0.05
var_value = np.percentile(final_values, confidence_level * 100)
print(f"Value at Risk (VaR) at {confidence_level*100:.0f}% confidence:")
print(f"  There is a {confidence_level*100:.0f}% chance your portfolio will be worth less than ${var_value:,.0f}")
print(f"  Potential loss: ${initial_investment - var_value:,.0f} ({(initial_investment - var_value)/initial_investment*100:.1f}%)")
######################    Calculate Conditional Value at Risk (CVaR):
cvar_value = final_values[final_values <= var_value].mean()
print(f"\nConditional VaR (CVaR):")
print(f"  If things go badly (worst {confidence_level*100:.0f}% of outcomes), average portfolio value: ${cvar_value:,.0f}")
print(f"  Average loss in worst scenarios: ${initial_investment - cvar_value:,.0f}")
######################    Calculate probability of profit/loss:
prob_profit = (final_values > initial_investment).sum() / num_simulations * 100
prob_double = (final_values > initial_investment * 2).sum() / num_simulations * 100
prob_loss_50 = (final_values < initial_investment * 0.5).sum() / num_simulations * 100
print(f"\nProbability Analysis:")
print(f"  Probability of any profit: {prob_profit:.1f}%")
print(f"  Probability of doubling investment: {prob_double:.1f}%")
print(f"  Probability of losing 50%+: {prob_loss_50:.1f}%")
######################  Calculate expected value and return:
expected_value = final_values.mean()
expected_return = (expected_value - initial_investment) / initial_investment * 100
print(f"\nExpected Outcomes:")
print(f"  Expected Portfolio Value: ${expected_value:,.0f}")
print(f"  Expected Return: {expected_return:.1f}%")

##################      Create a comprehensive risk dashboard:
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
percentile_95 = np.percentile(final_values, 95)
percentile_5 = np.percentile(final_values, 5)
median_value = np.median(final_values)
axes[0, 0].hist(final_values, bins=50, alpha=0.7, color='#00BFA5', edgecolor='black')
axes[0, 0].axvline(x=initial_investment, color='#FF7043', linestyle='--', linewidth=3, label=f'Initial: ${initial_investment:,.0f}')
axes[0, 0].axvline(x=median_value, color='#FFC107', linestyle='-', linewidth=3, label=f'Median: ${median_value:,.0f}')
axes[0, 0].axvline(x=percentile_5, color='red', linestyle=':', linewidth=2, label=f'5th %ile: ${percentile_5:,.0f}')
axes[0, 0].axvline(x=percentile_95, color='green', linestyle=':', linewidth=2, label=f'95th %ile: ${percentile_95:,.0f}')
axes[0, 0].set_title('Distribution of Final Portfolio Values', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('Portfolio Value ($)')
axes[0, 0].set_ylabel('Frequency')
axes[0, 0].legend()
axes[0, 0].grid(alpha=0.3)
returns_pct = (final_values - initial_investment) / initial_investment * 100
axes[0, 1].hist(returns_pct, bins=50, alpha=0.7, color='#FF7043', edgecolor='black')
axes[0, 1].axvline(x=0, color='#333', linestyle='--', linewidth=3, label='Break Even')
axes[0, 1].axvline(x=np.median(returns_pct), color='#FFC107', linestyle='-', linewidth=3, label=f'Median: {np.median(returns_pct):.1f}%')
axes[0, 1].set_title('Distribution of Returns', fontsize=14, fontweight='bold')
axes[0, 1].set_xlabel('Return (%)')
axes[0, 1].set_ylabel('Frequency')
axes[0, 1].legend()
axes[0, 1].grid(alpha=0.3)
percentiles_to_plot = [5, 10, 25, 50, 75, 90, 95]
colors_map = {5: 'red', 10: 'orange', 25: '#FF7043', 50: '#FFC107', 75: '#00BFA5', 90: 'lightgreen', 95: 'green'}
for p in percentiles_to_plot:
    axes[1, 0].plot(np.percentile(simulation_results, p, axis=1), label=f'{p}th %ile', linewidth=2, color=colors_map[p])
axes[1, 0].axhline(y=initial_investment, color='#333', linestyle='--', linewidth=2, label='Initial')
axes[1, 0].set_title('Portfolio Value Percentiles Over Time', fontsize=14, fontweight='bold')
axes[1, 0].set_xlabel('Trading Days')
axes[1, 0].set_ylabel('Portfolio Value ($)')
axes[1, 0].legend(loc='best', fontsize=8)
axes[1, 0].grid(alpha=0.3)
risk_metrics = {
    'Expected Value': expected_value,
    'Median Value': median_value,
    '95th Percentile': percentile_95,
    '5th Percentile (VaR)': percentile_5,
    'CVaR (avg worst 5%)': cvar_value
}
metric_names = list(risk_metrics.keys())
metric_values = list(risk_metrics.values())
colors_bars = ['#FFC107', '#FFC107', 'green', 'red', 'darkred']
bars = axes[1, 1].barh(metric_names, metric_values, color=colors_bars, alpha=0.7, edgecolor='black')
axes[1, 1].axvline(x=initial_investment, color='#333', linestyle='--', linewidth=3, label='Initial Investment')
axes[1, 1].set_title('Key Risk Metrics', fontsize=14, fontweight='bold')
axes[1, 1].set_xlabel('Portfolio Value ($)')
axes[1, 1].legend()
axes[1, 1].grid(alpha=0.3, axis='x')
for bar in bars:
    width = bar.get_width()
    axes[1, 1].text(width, bar.get_y() + bar.get_height()/2, f'${width:,.0f}', ha='left', va='center', fontsize=9, fontweight='bold')
plt.tight_layout()
plt.show()

##################    Create a probability scenario table:
scenarios = [
    ("Catastrophic Loss (>50%)", (final_values < initial_investment * 0.5).sum() / num_simulations * 100),
    ("Significant Loss (20-50%)", ((final_values >= initial_investment * 0.5) & (final_values < initial_investment * 0.8)).sum() / num_simulations * 100),
    ("Moderate Loss (0-20%)", ((final_values >= initial_investment * 0.8) & (final_values < initial_investment)).sum() / num_simulations * 100),
    ("Moderate Gain (0-20%)", ((final_values >= initial_investment) & (final_values < initial_investment * 1.2)).sum() / num_simulations * 100),
    ("Good Gain (20-50%)", ((final_values >= initial_investment * 1.2) & (final_values < initial_investment * 1.5)).sum() / num_simulations * 100),
    ("Excellent Gain (50-100%)", ((final_values >= initial_investment * 1.5) & (final_values < initial_investment * 2)).sum() / num_simulations * 100),
    ("Exceptional Gain (>100%)", (final_values >= initial_investment * 2).sum() / num_simulations * 100),
]
print("\n" + "="*60)
print("SCENARIO PROBABILITY TABLE")
print("="*60)
for scenario, probability in scenarios:
    print(f"{scenario:.<40} {probability:>6.2f}%")
print("="*60)

#######################     Document your decision framework:
decision_summary = f"""
MONTE CARLO SIMULATION DECISION SUMMARY
{'='*60}
Portfolio: {', '.join([f'{t} ({w*100:.0f}%)' for t, w in zip(tickers, weights)])}
Initial Investment: ${initial_investment:,.0f}
Time Horizon: {days_to_simulate} days
{'='*60}
EXPECTED OUTCOMES:
- Expected Final Value: ${expected_value:,.0f}
- Median Final Value: ${median_value:,.0f}
- Expected Return: {expected_return:.1f}%
RISK METRICS:
- 5% VaR: ${percentile_5:,.0f} (potential loss: ${initial_investment - percentile_5:,.0f})
- CVaR (worst 5% avg): ${cvar_value:,.0f}
- 95% Confidence Interval: ${percentile_5:,.0f} to ${percentile_95:,.0f}
PROBABILITY ANALYSIS:
- Probability of Profit: {prob_profit:.1f}%
- Probability of 50%+ Loss: {prob_loss_50:.1f}%
- Probability of Doubling: {prob_double:.1f}%
{'='*60}
RECOMMENDATION:
[Based on the numbers above, write your decision here]
"""
print(decision_summary)

#######################     Create a new folder for your project:
import os
project_dir = '/content/monte_carlo_app'
os.makedirs(project_dir, exist_ok=True)
print(f"Project directory created: {project_dir}")

######################     Create the main application file:
app_code = '''
import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
st.set_page_config(page_title="Monte Carlo Portfolio Simulator", layout="wide")
st.title("📊 Monte Carlo Portfolio Risk Simulator")
st.markdown("Analyze portfolio risk using Monte Carlo simulation with real market data")
with st.sidebar:
    st.header("Portfolio Configuration")
    tickers_input = st.text_input("Stock Tickers (comma-separated)", "AAPL,MSFT,TSLA")
    tickers = [t.strip().upper() for t in tickers_input.split(",")]
    weights_input = st.text_input("Weights (comma-separated, must sum to 1)", "0.4,0.4,0.2")
    weights = np.array([float(w.strip()) for w in weights_input.split(",")])
    initial_investment = st.number_input("Initial Investment ($)", min_value=1000, value=10000, step=1000)
    days_to_simulate = st.number_input("Days to Simulate", min_value=30, max_value=1260, value=252, step=30)
    num_simulations = st.number_input("Number of Simulations", min_value=1000, max_value=50000, value=10000, step=1000)
    run_simulation = st.button("Run Simulation", type="primary")
if run_simulation:
    if len(tickers) != len(weights) or not np.isclose(weights.sum(), 1.0):
        st.error("Number of tickers must match number of weights, and weights must sum to 1.0")
    else:
        with st.spinner("Downloading market data..."):
            end_date = datetime.now()
            start_date = end_date - timedelta(days=1825)
            data = yf.download(tickers, start=start_date, end=end_date)['Adj Close']
            returns = data.pct_change().dropna()
        mean_returns = returns.mean()
        volatility = returns.std()
        portfolio_return = np.dot(weights, mean_returns)
        portfolio_volatility = np.sqrt(np.dot(weights.T, np.dot(returns.cov(), weights)))
        with st.spinner(f"Running {num_simulations:,} Monte Carlo simulations..."):
            simulation_results = np.zeros((days_to_simulate, num_simulations))
            for sim in range(num_simulations):
                daily_returns = np.random.normal(portfolio_return, portfolio_volatility, days_to_simulate)
                price_path = initial_investment * np.exp(np.cumsum(daily_returns))
                simulation_results[:, sim] = price_path
        final_values = simulation_results[-1, :]
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Expected Value", f"${final_values.mean():,.0f}", f"{((final_values.mean() - initial_investment) / initial_investment * 100):.1f}%")
        with col2:
            st.metric("Median Value", f"${np.median(final_values):,.0f}")
        with col3:
            var_5 = np.percentile(final_values, 5)
            st.metric("5% VaR", f"${var_5:,.0f}", f"-${initial_investment - var_5:,.0f}", delta_color="inverse")
        with col4:
            prob_profit = (final_values > initial_investment).sum() / num_simulations * 100
            st.metric("Probability of Profit", f"{prob_profit:.1f}%")
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes[0, 0].hist(final_values, bins=50, alpha=0.7, color='#00BFA5', edgecolor='black')
        axes[0, 0].axvline(x=initial_investment, color='#FF7043', linestyle='--', linewidth=2, label='Initial')
        axes[0, 0].axvline(x=np.median(final_values), color='#FFC107', linestyle='-', linewidth=2, label='Median')
        axes[0, 0].set_title('Distribution of Final Portfolio Values')
        axes[0, 0].set_xlabel('Portfolio Value ($)')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].legend()
        axes[0, 0].grid(alpha=0.3)
        percentiles = [5, 25, 50, 75, 95]
        for p in percentiles:
            axes[0, 1].plot(np.percentile(simulation_results, p, axis=1), label=f'{p}th %ile', linewidth=2)
        axes[0, 1].axhline(y=initial_investment, color='#FF7043', linestyle='--', linewidth=2)
        axes[0, 1].set_title('Percentile Bands Over Time')
        axes[0, 1].set_xlabel('Days')
        axes[0, 1].set_ylabel('Portfolio Value ($)')
        axes[0, 1].legend()
        axes[0, 1].grid(alpha=0.3)
        returns_pct = (final_values - initial_investment) / initial_investment * 100
        axes[1, 0].hist(returns_pct, bins=50, alpha=0.7, color='#FF7043', edgecolor='black')
        axes[1, 0].axvline(x=0, color='black', linestyle='--', linewidth=2)
        axes[1, 0].set_title('Distribution of Returns')
        axes[1, 0].set_xlabel('Return (%)')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].grid(alpha=0.3)
        sample_paths = np.random.choice(num_simulations, 100, replace=False)
        for path in sample_paths:
            axes[1, 1].plot(simulation_results[:, path], alpha=0.2, linewidth=0.5, color='#00BFA5')
        axes[1, 1].axhline(y=initial_investment, color='#FF7043', linestyle='--', linewidth=2)
        axes[1, 1].set_title('Sample Simulation Paths')
        axes[1, 1].set_xlabel('Days')
        axes[1, 1].set_ylabel('Portfolio Value ($)')
        axes[1, 1].grid(alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        st.subheader("Risk Metrics Summary")
        scenarios = [
            ("Catastrophic Loss (>50%)", (final_values < initial_investment * 0.5).sum() / num_simulations * 100),
            ("Significant Loss (20-50%)", ((final_values >= initial_investment * 0.5) & (final_values < initial_investment * 0.8)).sum() / num_simulations * 100),
            ("Moderate Loss (0-20%)", ((final_values >= initial_investment * 0.8) & (final_values < initial_investment)).sum() / num_simulations * 100),
            ("Moderate Gain (0-20%)", ((final_values >= initial_investment) & (final_values < initial_investment * 1.2)).sum() / num_simulations * 100),
            ("Good Gain (20-50%)", ((final_values >= initial_investment * 1.2) & (final_values < initial_investment * 1.5)).sum() / num_simulations * 100),
            ("Excellent Gain (50-100%)", ((final_values >= initial_investment * 1.5) & (final_values < initial_investment * 2)).sum() / num_simulations * 100),
            ("Exceptional Gain (>100%)", (final_values >= initial_investment * 2).sum() / num_simulations * 100),
        ]
        scenarios_df = pd.DataFrame(scenarios, columns=["Scenario", "Probability (%)"])
        st.dataframe(scenarios_df, use_container_width=True)
'''
with open(f'{project_dir}/app.py', 'w') as f:
    f.write(app_code)
print("app.py created successfully")

######   Create requirements.txt:
requirements = '''streamlit==1.28.0
yfinance==0.2.31
numpy==1.24.3
pandas==2.0.3
matplotlib==3.7.2
seaborn==0.12.2
scipy==1.11.2
'''
with open(f'{project_dir}/requirements.txt', 'w') as f:
    f.write(requirements)
print("requirements.txt created successfully")
########   Create README.md:
readme = '''# Monte Carlo Portfolio Risk Simulator
A web application that uses Monte Carlo simulation to analyze portfolio risk using real market data.
## Features
- Real-time market data from Yahoo Finance
- Customizable portfolio allocation
- 10,000+ Monte Carlo simulations
- Comprehensive risk metrics (VaR, CVaR, probability analysis)
- Interactive visualizations
## Installation
```bash
pip install -r requirements.txt
Usage
streamlit run app.py