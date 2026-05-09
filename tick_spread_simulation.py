from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

NEIGHBORS = {
    'Alabama': ['Florida', 'Georgia', 'Mississippi', 'Tennessee'],
    'Alaska': [],
    'Arkansas': ['Missouri', 'Tennessee', 'Mississippi', 'Louisiana', 'Texas', 'Oklahoma'],
    'Connecticut': ['New York', 'Massachusetts', 'Rhode Island'],
    'Delaware': ['Maryland', 'New Jersey', 'Pennsylvania'],
    'District of Columbia': ['Maryland', 'Virginia'],
    'Florida': ['Alabama', 'Georgia'],
    'Georgia': ['Florida', 'Alabama', 'Tennessee', 'South Carolina', 'North Carolina'],
    'Illinois': ['Wisconsin', 'Iowa', 'Missouri', 'Indiana', 'Kentucky'],
    'Indiana': ['Illinois', 'Michigan', 'Ohio', 'Kentucky'],
    'Iowa': ['Minnesota', 'Wisconsin', 'Illinois', 'Missouri', 'Nebraska', 'South Dakota'],
    'Kansas': ['Nebraska', 'Missouri', 'Oklahoma'],
    'Kentucky': ['Illinois', 'Indiana', 'Ohio', 'West Virginia', 'Virginia', 'Tennessee', 'Missouri'],
    'Louisiana': ['Texas', 'Arkansas', 'Mississippi'],
    'Maine': ['New Hampshire'],
    'Maryland': ['Virginia', 'West Virginia', 'Pennsylvania', 'Delaware', 'District of Columbia'],
    'Massachusetts': ['Rhode Island', 'Connecticut', 'New York', 'Vermont', 'New Hampshire'],
    'Michigan': ['Wisconsin', 'Indiana', 'Ohio'],
    'Minnesota': ['North Dakota', 'South Dakota', 'Iowa', 'Wisconsin'],
    'Mississippi': ['Louisiana', 'Arkansas', 'Tennessee', 'Alabama'],
    'Missouri': ['Iowa', 'Illinois', 'Kentucky', 'Tennessee', 'Arkansas', 'Oklahoma', 'Kansas', 'Nebraska'],
    'Nebraska': ['South Dakota', 'Iowa', 'Missouri', 'Kansas'],
    'New Hampshire': ['Maine', 'Massachusetts', 'Vermont'],
    'New Jersey': ['New York', 'Pennsylvania', 'Delaware'],
    'New York': ['Pennsylvania', 'New Jersey', 'Connecticut', 'Massachusetts', 'Vermont'],
    'North Carolina': ['Virginia', 'Tennessee', 'Georgia', 'South Carolina'],
    'North Dakota': ['South Dakota', 'Minnesota'],
    'Ohio': ['Michigan', 'Indiana', 'Kentucky', 'West Virginia', 'Pennsylvania'],
    'Oklahoma': ['Kansas', 'Missouri', 'Arkansas', 'Texas'],
    'Pennsylvania': ['Ohio', 'West Virginia', 'Maryland', 'Delaware', 'New Jersey', 'New York'],
    'Rhode Island': ['Connecticut', 'Massachusetts'],
    'South Carolina': ['Georgia', 'North Carolina'],
    'South Dakota': ['North Dakota', 'Minnesota', 'Iowa', 'Nebraska'],
    'Tennessee': ['Kentucky', 'Virginia', 'North Carolina', 'Georgia', 'Alabama', 'Mississippi', 'Arkansas', 'Missouri'],
    'Texas': ['New Mexico', 'Oklahoma', 'Arkansas', 'Louisiana'],
    'Vermont': ['New York', 'New Hampshire', 'Massachusetts'],
    'Virginia': ['North Carolina', 'Tennessee', 'Kentucky', 'West Virginia', 'Maryland', 'District of Columbia'],
    'West Virginia': ['Ohio', 'Pennsylvania', 'Maryland', 'Virginia', 'Kentucky'],
    'Wisconsin': ['Minnesota', 'Iowa', 'Illinois', 'Michigan'],
}


def load_data(data_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(data_path, sep='\t', low_memory=False)
    df = df[df['countryCode'] == 'US'].copy()
    df = df[df['stateProvince'].notna()].copy()
    df['state'] = df['stateProvince'].astype(str).str.strip()
    df['year'] = pd.to_numeric(df['year'], errors='coerce')
    df = df[df['year'].notna()].copy()
    df['year'] = df['year'].astype(int)
    return df


def build_state_year_table(df: pd.DataFrame) -> pd.DataFrame:
    table = df.groupby(['state', 'year']).size().unstack(fill_value=0)
    for state in sorted(set(NEIGHBORS) | set(table.index)):
        if state not in table.index:
            table.loc[state] = 0
    table = table.sort_index()
    return table


def forecast_next_year(table: pd.DataFrame, forecast_year: int = 2027) -> pd.DataFrame:
    needed_years = [forecast_year - 1, forecast_year - 2, forecast_year - 3]
    for year in needed_years:
        if year not in table.columns:
            table[year] = 0

    recent = 0.5 * table[forecast_year - 1] + 0.3 * table[forecast_year - 2] + 0.2 * table[forecast_year - 3]
    trend = ((table[forecast_year - 1] - table[forecast_year - 3]) / 2.0).clip(lower=0)

    neighbor_pressure = pd.Series({
        state: np.mean([recent.get(neighbor, 0) for neighbor in NEIGHBORS.get(state, [])]) if NEIGHBORS.get(state) else 0
        for state in table.index
    })

    forecast_score = 0.6 * recent + 0.3 * neighbor_pressure + 0.1 * trend
    probability = 1 / (1 + np.exp(-(forecast_score - forecast_score.mean()) / (forecast_score.std() + 1e-9)))

    out = pd.DataFrame({
        'state': table.index,
        'recent_signal': recent.values,
        'trend_signal': trend.values,
        'neighbor_pressure': neighbor_pressure.values,
        'forecast_score': forecast_score.values,
        'relative_probability': probability.values,
        'historical_total': table.sum(axis=1).values,
    }).sort_values('forecast_score', ascending=False)

    return out


def monte_carlo_simulation(forecast_df: pd.DataFrame, n_runs: int = 1000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    lam = np.clip(forecast_df['forecast_score'].to_numpy(), 0.1, None)
    sims = rng.poisson(lam=lam, size=(n_runs, len(lam)))

    summary = pd.DataFrame({
        'state': forecast_df['state'].to_numpy(),
        'expected_simulated_count': sims.mean(axis=0),
        'p10': np.percentile(sims, 10, axis=0),
        'p50': np.percentile(sims, 50, axis=0),
        'p90': np.percentile(sims, 90, axis=0),
    })
    return summary.sort_values('expected_simulated_count', ascending=False)


def save_outputs(forecast_df: pd.DataFrame, mc_df: pd.DataFrame, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    forecast_df.to_csv(output_dir / 'state_forecast_scores.csv', index=False)
    mc_df.to_csv(output_dir / 'monte_carlo_summary.csv', index=False)

    top = forecast_df.head(12).iloc[::-1]
    plt.figure(figsize=(10, 7))
    plt.barh(top['state'], top['forecast_score'])
    plt.xlabel('Forecast score')
    plt.ylabel('State')
    plt.title('Tick spread forecast: highest-risk states for next year')
    plt.tight_layout()
    plt.savefig(output_dir / 'top_states_forecast.png', dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description='Simple state-level tick spread simulation using GBIF occurrence data.')
    parser.add_argument('--data', default='occurrence tick.txt', help='Path to the occurrence TSV file')
    parser.add_argument('--output', default='outputs', help='Directory to write forecast files')
    parser.add_argument('--forecast-year', type=int, default=2027, help='Year to forecast')
    parser.add_argument('--runs', type=int, default=1000, help='Monte Carlo simulation runs')
    args = parser.parse_args()

    df = load_data(args.data)
    table = build_state_year_table(df)
    forecast_df = forecast_next_year(table, forecast_year=args.forecast_year)
    mc_df = monte_carlo_simulation(forecast_df, n_runs=args.runs)
    save_outputs(forecast_df, mc_df, args.output)

    print('\nTop 10 forecast states:')
    print(forecast_df[['state', 'forecast_score', 'relative_probability']].head(10).to_string(index=False))

    emerging = forecast_df[forecast_df['historical_total'] < 300].head(10)
    print('\nEmerging states with lower history but rising risk:')
    print(emerging[['state', 'forecast_score', 'historical_total']].to_string(index=False))


if __name__ == '__main__':
    main()
