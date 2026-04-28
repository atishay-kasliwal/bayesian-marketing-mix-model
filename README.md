# Bayesian Marketing Mix Model (MMM)

End-to-end Bayesian Marketing Mix Model (MMM) analyzing the impact of 5 media channels on sales using PyMC-Marketing. The project covers the full data science workflow — from data simulation and EDA to Bayesian modeling, A/B holdout validation, channel ROI and ROAS estimation, budget optimization, and an interactive Tableau dashboard for stakeholder reporting.

Built to demonstrate production-grade marketing analytics skills including statistical hypothesis testing, Monte Carlo simulation, adstock and saturation effects, and data-driven budget allocation.

## Project Structure

```
bayesian-marketing-mix-model/
├── notebooks/
│   ├── 01_eda_visualization.ipynb
│   ├── 02_mmm_modeling.ipynb
│   ├── 03_holdout_validation.ipynb
│   └── 04_budget_optimization.ipynb
├── data/
│   └── generate_data.py
├── src/
│   └── mmm_utils.py
├── dashboard/
│   └── mmm_results.csv
└── requirements.txt
```

## Stack
- **Modeling:** Python, PyMC-Marketing, Prophet, scikit-learn
- **Data Analysis:** Pandas, NumPy, SciPy
- **Visualization:** Matplotlib, Seaborn, Plotly, Tableau
- **Validation:** A/B holdout testing, statistical hypothesis testing, Monte Carlo simulation

## Key Features
- Adstock and saturation effect modeling
- Channel ROI and ROAS estimation across 5 media channels
- Bayesian inference with probabilistic forecasting
- A/B holdout validation and cross-validation
- Budget optimization and scenario planning
- Interactive Tableau dashboard for stakeholder reporting
