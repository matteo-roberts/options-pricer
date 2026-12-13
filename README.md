# Option Pricer

Prices European call and put options using the Black-Scholes formula, tested against independently computed values.

## Black-Scholes

`black_scholes.py` prices European call and put options. The model assumes:

1. Asset prices follow a log-normal random walk
2. The risk-free interest rate $r$ and volatility $\sigma$ are constant
3. There are no transaction costs associated with hedging
4. The underlying asset pays no dividends during the life of the option
5. There are no arbitrage opportunities
6. The underlying asset can be traded continuously
7. Short selling is permitted and assets are divisible

Here $S$ is the current asset price, $K$ the strike price, $T$ the time to expiry in years, $r$ the risk-free rate, $\sigma$ the volatility, and $N$ the standard normal cumulative distribution function.

The call and put prices are:

$$
C = S\,N(d_1) - K e^{-rT} N(d_2)
$$

$$
P = K e^{-rT} N(-d_2) - S\,N(-d_1)
$$

where

$$
d_1 = \frac{\ln(S/K) + \left(r + \tfrac{1}{2}\sigma^2\right)T}{\sigma\sqrt{T}},
\qquad
d_2 = d_1 - \sigma\sqrt{T}
$$

$$
N(x) = \frac{1}{\sqrt{2\pi}} \int_{-\infty}^{x} e^{-s^2/2}\, ds
$$

$N(d_1)$ is the call's delta: how much its price changes per unit change in $S$. $N(d_2)$ is the risk-neutral probability that the call finishes in the money.

## The Greeks

The Greeks measure how an option's price responds to changes in its inputs. All are computed analytically in `black_scholes.py`, in raw units (theta per year, vega per unit $\sigma$, rho per unit $r$).

| Greek | Definition | Call | Put |
|---|---|---|---|
| Delta | $\partial V / \partial S$ | $N(d_1)$ | $N(d_1) - 1$ |
| Gamma | $\partial^2 V / \partial S^2$ | $\dfrac{N'(d_1)}{S\sigma\sqrt{T}}$ | same as call |
| Vega | $\partial V / \partial \sigma$ | $S N'(d_1)\sqrt{T}$ | same as call |
| Theta | $-\partial V / \partial T$ | $-\dfrac{S N'(d_1)\sigma}{2\sqrt{T}} - rKe^{-rT}N(d_2)$ | $-\dfrac{S N'(d_1)\sigma}{2\sqrt{T}} + rKe^{-rT}N(-d_2)$ |
| Rho | $\partial V / \partial r$ | $KTe^{-rT}N(d_2)$ | $-KTe^{-rT}N(-d_2)$ |

$N'$ is the standard normal probability density function.

![Gamma against asset price for five expiries](images/Gamma_vs_asset_price.png)

Gamma peaks near the strike, and the peak becomes much taller and narrower as expiry approaches, so at-the-money options close to expiry need very frequent rehedging. Charts and explanations for every Greek are in [`01_greeks.ipynb`](01_greeks.ipynb).

## Monte Carlo
<p align="center">
  <img src="images/price_paths.png" width="600">
  <br>
  <sub>20 simulated price paths over 252 trading days</sub>
</p>

`mc_price_call_se` and `mc_price_put_se` price the same options by simulation. They draw $n$ terminal prices

$$
S_T = S\exp\!\left[\left(r - \tfrac{1}{2}\sigma^2\right)T + \sigma\sqrt{T}\,Z\right], \qquad Z \sim N(0,1)
$$

and average the discounted payoff, $C \approx e^{-rT}\,\overline{\max(S_T - K, 0)}$. Each also returns the standard error $e^{-rT}s/\sqrt{n}$, where $s$ is the sample standard deviation of the payoffs.

![Monte Carlo call price converging to Black-Scholes](images/convergence.png)

The estimate converges to the Black-Scholes price of £10.4506, and the ±2 standard error band narrows as $1/\sqrt{n}$. Each 100× increase in simulations gives one more decimal place of accuracy. The band is a 95% interval, not a guarantee: with this seed it misses at two small $n$. The error-scaling and $S_T$ distribution charts are in [`02_monte_carlo.ipynb`](02_monte_carlo.ipynb).

## Testing

Tests are in `test_black_scholes.py` and run with pytest. They use 9 cases: at, in and out of the money, short expiry, high volatility, a zero interest rate, a textbook example, and edge cases with near-zero volatility and near-zero time to expiry.

- **Reference values:** prices, $d_1$, $d_2$ and all Greeks match independently computed values.
- **Put-call parity:** $C - P = S - Ke^{-rT}$ holds to within $10^{-10}$.
- **Finite differences:** each analytic Greek matches a central finite-difference estimate from the price functions, with step sizes scaled to each input.
- **Greek parity:** differentiating put-call parity gives $\Delta_C - \Delta_P = 1$, $\Theta_C - \Theta_P = -rKe^{-rT}$ and $\rho_C - \rho_P = KTe^{-rT}$, all verified to within $10^{-10}$.
- **Monte Carlo:** with a fixed seed and $n = 10^6$, call and put estimates lie within 3 standard errors of the formula for cases 1–7. The near-zero $\sigma$ and $T$ cases are skipped, because they are degenerate for simulation.

Not yet supported: $\sigma = 0$ or $T = 0$, which divide by zero.

##Implied Volatility

<a>href="https://people.stat.ucla.edu/nchristo/statistics_c183_c283/statc183c283_implied_volatility.pdf?googsrc=ai-uk" UCLA, Implied Volatilities</a>


## How to run

```
python -m venv .venv
.venv\Scripts\activate        # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python -m pytest
```

Open `01_greeks.ipynb` and `02_monte_carlo.ipynb` with the `.venv` kernel to reproduce the charts.

## Next steps
- Implied volatility from real SPY option prices
