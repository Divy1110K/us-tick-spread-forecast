# Tick Spread Simulation (State-Level Forecast)

This project uses your uploaded GBIF tick occurrence file to build a **simple exploratory simulation** of where ticks may appear more strongly next.

## What it does
- reads the GBIF `occurrence(1).txt` file
- aggregates records by **US state** and **year**
- estimates next-year risk using:
  - recent activity
  - recent trend
  - pressure from neighboring states
- runs a Monte Carlo simulation to create a rough expected range
- exports ranked forecast tables and a chart

## Important note
This is **not a medical or ecological certainty model**. It is a project-style forecasting simulation for exploration, presentation, and GitHub. A stronger scientific model would also include:
- climate variables
- host species data
- land cover / habitat suitability
- seasonality by month
- sampling bias correction

## Files
- `tick_spread_simulation.py` -> main script
- `outputs/state_forecast_scores.csv` -> state ranking
- `outputs/monte_carlo_summary.csv` -> simulation summary
- `outputs/top_states_forecast.png` -> chart

## How to run
```bash
pip install pandas numpy matplotlib
python tick_spread_simulation.py --data "occurrence(1).txt" --output outputs --forecast-year 2027 --runs 1000
```

## How to explain it in GitHub
You can say:

> Built a state-level forecasting simulation for tick spread using GBIF occurrence data. The model combines recent records, trend behavior, and geographic spillover from neighboring states to estimate where future activity is most likely to intensify.

## Suggested next upgrade
A great next version would predict by **county** instead of state and add **temperature / humidity** variables.
