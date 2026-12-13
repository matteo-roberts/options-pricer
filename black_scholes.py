"""symbols: sigma (volatility), S (current asset price), K (exercise price), r (risk free rate), T (time to expiry)"""
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
import random

pi = np.pi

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
    
#monte carlo functions

def mc_price_call(S, K, T, r, sigma, n, seed):
    """Generate Normal val, find S, find max payoff, C ≈ e^(−rT) × average of max(S_T − K, 0), Then compare that with bs_price_call at the same inputs. With 100,000 simulations, they should agree to within a few pence. S_T = S₀ · exp[(r − ½σ²)T + σ√T · Z], where Z ~ N(0, 1)"""
    rng = np.random.default_rng(seed)  
    Z = rng.normal(0,1,n)                                   #Generates an array with n elements of z values
    S_T = S*np.exp((r-0.5*sigma**2)*T+sigma*np.sqrt(T)*Z)   #Producing array of n asset values at expiry
    payoffs = np.maximum(S_T-K, 0)                          #Producing array of n payoffs, either 0 or payoff
    payoff_mean = np.mean(payoffs)                          #Mean of payoffs
    C = np.exp(-r*T)*payoff_mean                            #discounted to today at the risk-free rate
    return C

def mc_price_call_se(S, K, T, r, sigma, n, seed):
    """Same simulation as mc_price_call, but also returns the standard error of the estimate. SE = e^(−rT) × sd(payoffs) / √n"""
    rng = np.random.default_rng(seed)
    Z = rng.normal(0,1,n)                                   #Generates an array with n elements of z values
    S_T = S*np.exp((r-0.5*sigma**2)*T+sigma*np.sqrt(T)*Z)   #Producing array of n asset values at expiry
    payoffs = np.maximum(S_T-K, 0)                          #Producing array of n payoffs, either 0 or payoff
    C = np.exp(-r*T)*np.mean(payoffs)                       #discounted mean payoff
    SE = np.exp(-r*T)*np.std(payoffs, ddof=1)/np.sqrt(n)    #discounted sample sd over √n
    return C, SE

def mc_price_put_se(S, K, T, r, sigma, n, seed):
    """Monte Carlo put price and its standard error. P ≈ e^(−rT) × average of max(K − S_T, 0)"""
    rng = np.random.default_rng(seed)
    Z = rng.normal(0,1,n)                                   #Generates an array with n elements of z values
    S_T = S*np.exp((r-0.5*sigma**2)*T+sigma*np.sqrt(T)*Z)   #Producing array of n asset values at expiry
    payoffs = np.maximum(K-S_T, 0)                          #put payoffs, either 0 or K - S_T
    P = np.exp(-r*T)*np.mean(payoffs)                       #discounted mean payoff
    SE = np.exp(-r*T)*np.std(payoffs, ddof=1)/np.sqrt(n)    #discounted sample sd over √n
    return P, SE


"""def nr_target(C, S, K, T, r, sigma):  
    nr_target = bs_price_call(S, K, T, r, sigma)-C
    return nr_target
    
def nr_derivative(S, K, T, r, sigma):
    nr_derivative = vega(S, K, T, r, sigma)
    return nr_derivative

def implied_vol_call(C, S, K, T, r):
    sigma_old = 0.1 # first estimate 
    
    #newton raphson method
    sigma_new = sigma_old - nr_target(C, S, K, T, r, sigma_old)/nr_derivative(S, K, T, r, sigma_old)
    
    attempts = 0
    max_attempts = 100
    
    while np.abs(sigma_old-sigma_new) > 1e-6 and attempts < max_attempts: 
        sigma_old = sigma_new
        sigma_new = sigma_old - nr_target(C, S, K, T, r, sigma_old)/nr_derivative(S, K, T, r, sigma_old)
        attempts += 1
    return sigma_new  """
    
def implied_vol_call(market_price_call, S, K, T, r):
    lower_bound = np.maximum(S-K*np.exp(-r*T), 0)           #the lowest a call can pay, from C-P = S - Ke**(-rT)
    upper_bound = S
    if market_price_call <= lower_bound or market_price_call >= S:
        return np.nan
    call_objective = lambda sigma: bs_price_call(S, K, T, r, sigma) - market_price_call
    try:
        return brentq(call_objective, 1e-6, 5.0)
    except ValueError:
        return np.nan
    
def implied_vol_put(market_price_put, S, K, T, r):
    lower_bound = np.maximum(K*np.exp(-r*T)-S, 0) 
    upper_bound = K*np.exp(-r*T)
    if market_price_put <= lower_bound or market_price_put >= upper_bound:
        return np.nan
    put_objective = lambda sigma: bs_price_put(S, K, T, r, sigma) - market_price_put
    try:
        return brentq(put_objective, 1e-6, 5.0)
    except ValueError:
        return np.nan
