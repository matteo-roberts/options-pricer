"""symbols: sigma (volatility), S (current asset price), K (exercise price), r (risk free rate), T (time to expiry)"""
import numpy as np
from scipy.stats import norm

def d_1(S, K, T, r, sigma):
    """d_1 how many sd the S lies above K"""
    return (np.log(S/K)+(r+0.5*((sigma)**2))*T)/(sigma*np.sqrt(T))
    
def d_2(S, K, T, r, sigma):
    """d_2 how far above K is the expected log(S) in sd, d₂ = d₁ - σ√T"""
    return d_1(S, K, T, r, sigma) - sigma*np.sqrt(T)
    
def bs_price_call(S, K, T, r, sigma):
    """Function outputs black_scholes price of a call option"""
    return S*norm.cdf(d_1(S, K, T, r, sigma))-K*np.exp(-r*T)*norm.cdf(d_2(S, K, T, r, sigma))

def bs_price_put(S, K, T, r, sigma):
    """Function outputs black_scholes price of a put option"""
    return K*np.exp(-r*T)*(norm.cdf(-d_2(S, K, T, r, sigma))) - S*(norm.cdf(-d_1(S, K, T, r, sigma)))

#Defining the greeks

def delta_call(S, K, T, r, sigma):
    """delta_call / delta_put: "Change in option price per unit change in the underlying price S"""
    return norm.cdf(d_1(S, K, T, r, sigma))
def delta_put(S, K, T, r, sigma):
    return norm.cdf(d_1(S, K, T, r, sigma)) - 1

def gamma(S, K, T, r, sigma):
    """gamma: Change in delta per unit change in S (the same for calls and puts)"""
    return (norm.pdf(d_1(S, K, T, r, sigma))) / (S*sigma*np.sqrt(T))

def vega(S, K, T, r, sigma):
    """Change in option price per unit change in sigma, i.e. per 100 vol points (divide by 100 for per vol point). The same for calls and puts."""
    return S*norm.pdf(d_1(S, K, T, r, sigma))*np.sqrt(T)
    
def theta_call(S, K, T, r, sigma):
    """Change in option price per year of calendar time passing, i.e. as T decreases (divide by 365 for per calendar day)."""
    return -(S*norm.pdf(d_1(S, K, T, r, sigma))*sigma)/(2*np.sqrt(T)) - r*K*np.exp(-r*T)*norm.cdf(d_2(S, K, T, r, sigma))
def theta_put(S, K, T, r, sigma):
    return -(S*norm.pdf(d_1(S, K, T, r, sigma))*sigma)/(2*np.sqrt(T)) + r*K*np.exp(-r*T)*norm.cdf(-d_2(S, K, T, r, sigma))
   
def rho_call(S, K, T, r, sigma): 
    """Change in option price per unit change in r, i.e. per 100 percentage points (divide by 100 for per percentage point)."""
    return K*T*np.exp(-r*T)*norm.cdf(d_2(S, K, T, r, sigma))
def rho_put(S, K, T, r, sigma): 
    return -K*T*np.exp(-r*T)*norm.cdf(-d_2(S, K, T, r, sigma))
    