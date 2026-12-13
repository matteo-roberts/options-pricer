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
## Implied volatility

`implied_vol_call` and `implied_vol_put` find the volatility that makes the Black-Scholes price match a market price, using Brent's method (`scipy.optimize.brentq`). Prices outside the no-arbitrage bounds return `NaN`. Round-trip tests price an option with a known $\sigma$ and check that the function recovers it.

I downloaded SPY option chains from Yahoo Finance with `yfinance` (`download_spy_options.py`), saved a dated snapshot to `data/`, and kept quotes with a live bid and ask, strikes within 80–120% of spot, open interest above the 25th percentile, and out-of-the-money options only (puts below spot, calls above). Prices are bid-ask midpoints; $r$ is the 13-week US Treasury bill yield.

<p align="center">
  <img src="images/iv_skew.png" width="600">
  <br>
  <sub>SPY implied volatility against strike for four expiries</sub>
</p>

Black-Scholes assumes one constant volatility, which would make every line flat. Instead, implied volatility is far higher for low strikes: the market prices crash risk and demand for downside protection that a log-normal model ignores. The skew is steepest for short expiries. My implied volatilities closely match Yahoo's own values for calls, and the 1-month at-the-money value is about 2 points below the VIX, as expected given the skew.

<p align="center">
  <img src="images/iv_surface.png" width="600">
  <br>
  <sub>Implied volatility surface: moneyness against time to expiry</sub>
</p>

Full analysis in [`03_implied_vol.ipynb`](03_implied_vol.ipynb).

## Limitations

- **American options:** SPY options can be exercised early, while Black-Scholes prices European options. Using only out-of-the-money options reduces, but does not remove, the effect.
- **Dividends:** SPY pays dividends and the model assumes none, so the forward price is overstated. This is the likely cause of my put-side implied volatilities sitting 1–2 points above Yahoo's.
- **Data quality:** Yahoo Finance data is unofficial and delayed. Implied volatilities are from a single snapshot and are illustrative.
- **Interest rate:** a single 13-week Treasury bill yield is used for every expiry, without converting to continuous compounding.
- **Expiry timing:** time to expiry is measured to midnight on the expiry date, not to the 4pm New York close.
- **Model scope:** the functions do not handle $\sigma = 0$ or $T = 0$.


<a>href="https://people.stat.ucla.edu/nchristo/statistics_c183_c283/statc183c283_implied_volatility.pdf?googsrc=ai-uk" UCLA, Implied Volatilities, one of my sources</a>


## How to run

```
python -m venv .venv
.venv\Scripts\activate        # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python -m pytest
python download_spy_options.py
```

Open `01_greeks.ipynb` and `02_monte_carlo.ipynb` with the `.venv` kernel to reproduce the charts.

## Next steps
- Dividend-adjusted forward; binomial pricing for American options
