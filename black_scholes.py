import numpy as np
from scipy.stats import norm

#symbols: sigma (volatility), S (current asset price), K (exercise price), r (risk free rate), T (time to expiry)

#d_1 how many sd the S lies above K
def d_1(S, K, T, r, sigma):
    x = (np.log(S/K)+(r+0.5*((sigma)**2))*T)/(sigma*np.sqrt(T))
    return x
    
#d_2 how far above K is the expected log(S) in sd, d₂ = d₁ − σ√T
def d_2(S, K, T, r, sigma):
    y = d_1(S, K, T, r, sigma) - sigma*np.sqrt(T)
    return y
    
#Function outputs black_scholes price of a call option
def bs_price_call(S, K, T, r, sigma):
    C = S*norm.cdf(d_1(S, K, T, r, sigma))-K*np.exp(-r*T)*norm.cdf(d_2(S, K, T, r, sigma))
    return C

#Function outputs black_scholes price of a put option
def bs_price_put(S, K, T, r, sigma):
    P = K*np.exp(-r*T)*(norm.cdf(-d_2(S, K, T, r, sigma))) - S*(norm.cdf(-d_1(S, K, T, r, sigma)))
    return P

if __name__ == "__main__":
    S     = np.array([100, 100, 100, 100,  100, 100, 42,  100,    100   ])
    K     = np.array([100, 110,  90, 100,  100, 100, 40,  100,    100   ])
    T     = np.array([1,   1,     1, 0.25, 1,   1,   0.5, 1,      0.0001])
    r     = np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.0, 0.10, 0.05, 0.05])
    sigma = np.array([0.2,  0.2,  0.2,  0.2,  0.4,  0.2, 0.2,  0.0001, 0.2])

    # Expected outputs, to 4 decimal places
    d1_expected   = np.array([0.35, -0.1266, 0.8768, 0.175, 0.325, 0.1, 0.7693, 500.0, 0.0035])
    d2_expected   = np.array([0.15, -0.3266, 0.6768, 0.075, -0.075, -0.1, 0.6278, 500.0, 0.0015])
    call_expected = np.array([10.4506, 6.0401, 16.6994, 4.615, 18.023, 7.9656, 4.7594, 4.8771, 0.08])
    put_expected  = np.array([5.5735, 10.6753, 2.3101, 3.3728, 13.1459, 7.9656, 0.8086, 0.0, 0.0795])


    assert np.allclose(d_1(S, K, T, r, sigma), d1_expected, atol=1e-4)
    assert np.allclose(d_2(S, K, T, r, sigma), d2_expected, atol=1e-4)
    assert np.allclose(bs_price_call(S, K, T, r, sigma), call_expected, atol=1e-4)
    assert np.allclose(bs_price_put(S, K, T, r, sigma), put_expected, atol=1e-4)

    #put-call  parity (C − P = S − K·e^(−rT)) tester
    lhs = bs_price_call(S, K, T, r, sigma) - bs_price_put(S, K, T, r, sigma)
    rhs = S - K*np.exp(-1*r*T) 

    assert np.allclose(lhs, rhs, atol=1e-10)