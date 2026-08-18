# Portfolio Optimization Engine

This project implements a Markowitz-style portfolio optimizer in Python. The objective is to build an efficient frontier by balancing expected return against portfolio risk, under a set of realistic constraints.

## Overview

Modern portfolio theory suggests that investors can reduce risk by combining assets with different return and covariance behaviors. The optimizer solves a constrained quadratic optimization problem to find the portfolio weights that minimize volatility for a target return, or maximize return for a target level of risk.

## Key concepts

- Expected returns: average historical return for each asset
- Covariance matrix: how asset returns move together
- Risk: portfolio variance or standard deviation
- Efficient frontier: set of optimal risk-return trade-offs

## Project structure

- `src/` contains the production code
- `notebooks/` is for exploratory analysis and experimentation
- `images/` stores plots and visual assets

## Usage

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the optimizer from the package:
   ```python
   from src.markowitz_optimizer import MarkowitzOptimizer
   ```

3. Build the efficient frontier and inspect results.

## Mathematical formulation

The optimization problem can be written as:

$$
\min_{w} \quad w^T \Sigma w
$$

subject to:

$$
\sum_i w_i = 1,
\quad
w_i \ge 0,
\quad
\mu^T w = r_t
$$

where:
- $w$ is the vector of portfolio weights
- $\Sigma$ is the covariance matrix
- $\mu$ is the vector of expected returns
- $r_t$ is the target portfolio return

## Notes

This engine is designed for educational and quantitative-analysis workflows, and can be extended to include constraints such as sector caps, short-selling restrictions, or transaction costs.
