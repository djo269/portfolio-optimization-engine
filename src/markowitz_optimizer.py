import numpy as np
import pandas as pd


class MarkowitzOptimizer:
    """A simple Markowitz portfolio optimizer using quadratic programming."""

    def __init__(self, returns_df):
        self.returns_df = returns_df
        self.assets = list(returns_df.columns)

    def expected_returns(self):
        return self.returns_df.mean().to_dict()

    def covariance_matrix(self):
        return self.returns_df.cov().to_numpy()

    def portfolio_return(self, weights):
        returns = self.expected_returns()
        return float(np.dot(weights, np.array([returns[a] for a in self.assets])))

    def portfolio_volatility(self, weights):
        cov = self.covariance_matrix()
        variance = weights @ cov @ weights
        return float(np.sqrt(max(variance, 0.0)))

    def optimize(self, target_return):
        n = len(self.assets)
        returns = np.array([self.expected_returns()[asset] for asset in self.assets])
        cov = self.covariance_matrix()

        ones = np.ones(n)
        A_eq = np.vstack([ones, returns])
        b_eq = np.array([1.0, target_return])

        # Solve the constrained minimum-variance problem with a Lagrange multiplier
        # This is a simplified closed-form version for the long-only fully-invested case.
        # For more general constraints, one would typically use scipy.optimize.minimize.
        inv_cov = np.linalg.inv(cov)
        a = inv_cov @ ones
        b = inv_cov @ returns
        numerator = target_return * (a @ ones) - (a @ returns)
        denominator = (b @ ones) * (a @ ones) - (a @ returns)

        if abs(denominator) < 1e-12:
            raise ValueError("Target return is not feasible under the current asset universe.")

        weights = (a * numerator - b * (a @ ones) + b * target_return) / denominator
        weights = np.clip(weights, 0, None)

        if np.isclose(weights.sum(), 0):
            raise ValueError("No feasible portfolio found for the target return.")

        weights = weights / weights.sum()
        return dict(zip(self.assets, weights.tolist()))

    def efficient_frontier(self, target_returns):
        frontier = []
        for target in target_returns:
            try:
                weights = self.optimize(target)
                frontier.append({
                    "target_return": target,
                    "weights": weights,
                    "portfolio_return": self.portfolio_return(np.array(list(weights.values()))),
                    "portfolio_volatility": self.portfolio_volatility(np.array(list(weights.values())))
                })
            except ValueError:
                continue
        return frontier
