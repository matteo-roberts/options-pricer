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

## Testing

I tested the functions on 9 cases: at, in and out of the money, short expiry, high volatility, a zero interest rate, a textbook example, and edge cases with near-zero volatility and near-zero time to expiry. Results match independently computed values to within $10^{-4}$ using `np.allclose`.

I also check put-call parity, which must hold exactly:

$$
C - P = S - K e^{-rT}
$$

It holds to within $10^{-10}$ for every case. The functions accept numpy arrays, so many options can be priced in one call.

Not yet supported: $\sigma = 0$ or $T = 0$, which divide by zero.

## How to run

```
pip install -r requirements.txt
python black_scholes.py
```

The tests run automatically. No output means every test passed.


## The Greeks (delta, gamma, vega, theta), 

1. Delta: Change in option price per unit change in the underlying price S

$$
\Delta = \frac{\partial V}{\partial S}
$$

2. Gamma: Change in delta per unit change in S (the same for calls and puts)

$$
\Gamma = \frac{\partial^2 V}{\partial S^2}
$$

3. Vega: Change in option price per unit change in sigma, i.e. per 100 vol points (divide by 100 for per vol point). The same for calls and puts.

$$
\nu = \frac{\partial V}{\partial \sigma}
$$

4. Theta: Change in option price per year of calendar time passing, i.e. as T decreases (divide by 365 for per calendar day)

$$
\Theta = \frac{\partial V}{\partial t}
$$

5. Rho: Change in option price per unit change in r, i.e. per 100 percentage points (divide by 100 for per percentage point).

$$
\rho = \frac{\partial V}{\partial r}
$$

## Next steps
- Test finite differences for greeks + put-call parity 
- Create greek plots
- A Monte Carlo price that converges to the formula
- Implied volatility from real SPY option prices
