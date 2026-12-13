import numpy as np
from black_scholes import d_1, d_2, bs_price_call, bs_price_put, delta_call, delta_put, gamma, vega, theta_call, theta_put, rho_call, rho_put, mc_price_call_se, mc_price_put_se, implied_vol_call, implied_vol_put

S     = np.array([100, 100, 100, 100,  100, 100, 42,  100,    100   ])
K     = np.array([100, 110,  90, 100,  100, 100, 40,  100,    100   ])
T     = np.array([1,   1,     1, 0.25, 1,   1,   0.5, 1,      0.0001])
r     = np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.0, 0.10, 0.05, 0.05])
sigma = np.array([0.2,  0.2,  0.2,  0.2,  0.4,  0.2, 0.2,  0.0001, 0.2])
args = (S, K, T, r, sigma)

# Expected outputs
d1_expected   = np.array([0.35, -0.1266, 0.8768, 0.175, 0.325, 0.1, 0.7693, 500.0, 0.0035])
d2_expected   = np.array([0.15, -0.3266, 0.6768, 0.075, -0.075, -0.1, 0.6278, 500.0, 0.0015])
call_expected = np.array([10.4506, 6.0401, 16.6994, 4.615, 18.023, 7.9656, 4.7594, 4.8771, 0.08])
put_expected  = np.array([5.5735, 10.6753, 2.3101, 3.3728, 13.1459, 7.9656, 0.8086, 0.0, 0.0795])
delta_call_expected = np.array([0.636831, 0.449648, 0.809703, 0.56946, 0.627409, 0.539828, 0.779131, 1.0, 0.501396])
delta_put_expected  = np.array([-0.363169, -0.550352, -0.190297, -0.43054, -0.372591, -0.460172, -0.220869, 0.0, -0.498604])
gamma_expected      = np.array([0.018762, 0.019788, 0.0135813, 0.039288, 0.0094605, 0.0198476, 0.0499627, 0.0, 1.9947])
vega_expected       = np.array([37.524, 39.576, 27.1626, 19.644, 37.842, 39.6953, 8.81342, 0.0, 0.39894])
theta_call_expected = np.array([-6.41403, -5.90384, -5.9298, -10.4742, -9.8043, -3.96953, -4.55909, -4.75615, -401.443])
theta_put_expected  = np.array([-1.65788, -0.672078, -1.64927, -5.53626, -5.04815, -3.96953, -0.754174, 0.0, -396.443])
rho_call_expected   = np.array([53.2325, 38.9247, 64.2709, 13.0828, 44.718, 46.0172, 13.982, 95.1229, 0.00500596])
rho_put_expected    = np.array([-41.8905, -65.7105, -21.3398, -11.6067, -50.4049, -53.9828, -5.04254, 0.0, -0.00499399])    

#Testing b-s formula
def test_d1_d2():
    np.testing.assert_allclose(d_1(*args), d1_expected, atol=1e-4)
    np.testing.assert_allclose(d_2(*args), d2_expected, atol=1e-4)    
    
def test_prices():
    np.testing.assert_allclose(bs_price_call(*args), call_expected, atol=1e-4)
    np.testing.assert_allclose(bs_price_put(*args), put_expected, atol=1e-4)
      
def test_put_call_parity():
    #put-call  parity (C − P = S − K·e^(−rT)) tester
    lhs = bs_price_call(*args) - bs_price_put(*args)
    rhs = S - K*np.exp(-r*T) 
    np.testing.assert_allclose(lhs, rhs, atol=1e-10)

def test_greeks_reference():
    #Testing Greeks
    np.testing.assert_allclose(delta_call(*args), delta_call_expected, atol=1e-4, rtol=1e-5)
    np.testing.assert_allclose(delta_put(*args), delta_put_expected, atol=1e-4, rtol=1e-5)
    np.testing.assert_allclose(gamma(*args), gamma_expected, atol=1e-4, rtol=1e-5)
    np.testing.assert_allclose(vega(*args), vega_expected, atol=1e-4, rtol=1e-5)
    np.testing.assert_allclose(theta_call(*args), theta_call_expected, atol=1e-4, rtol=1e-5)
    np.testing.assert_allclose(theta_put(*args), theta_put_expected, atol=1e-4, rtol=1e-5)
    np.testing.assert_allclose(rho_call(*args), rho_call_expected, atol=1e-4, rtol=1e-5)
    np.testing.assert_allclose(rho_put(*args), rho_put_expected, atol=1e-4, rtol=1e-5)

def test_delta_finite_difference():
    #delta is rate of change of option price compared to stock price ∂V/∂S
    h = 1e-4*S
    V_down_call = bs_price_call(S-h, K, T, r, sigma)
    V_up_call = bs_price_call(S+h, K, T, r, sigma)
    V_down_put = bs_price_put(S-h, K, T, r, sigma) 
    V_up_put = bs_price_put(S+h, K, T, r, sigma)
    #Take derivative
    finite_delta_call = (V_up_call-V_down_call)/(2*h)
    finite_delta_put = (V_up_put-V_down_put)/(2*h)
    #Testing
    np.testing.assert_allclose(finite_delta_call, delta_call(*args),atol=1e-5)
    np.testing.assert_allclose(finite_delta_put, delta_put(*args),atol=1e-5)

def test_gamma_finite_difference():
    #gamma is second derivative of option price compared to stock price ∂^2V/∂S^2
    h = 1e-4*S*sigma*np.sqrt(T)
    #generating call data
    V_down_call = bs_price_call(S-h, K, T, r, sigma)
    V_up_call = bs_price_call(S+h, K, T, r, sigma)
    V_call = bs_price_call(*args)
    #generating put data
    V_down_put = bs_price_put(S-h, K, T, r, sigma)
    V_up_put = bs_price_put(S+h, K, T, r, sigma)
    V_put = bs_price_put(*args)
    #central second difference: (V₊ − 2V + V₋)/h²
    finite_gamma_call = (V_up_call-2*V_call+V_down_call)/(h**2)
    finite_gamma_put = (V_up_put-2*V_put+V_down_put)/(h**2)
    #Testing
    np.testing.assert_allclose(finite_gamma_call, gamma(*args),atol=1e-4, rtol=1e-5)
    np.testing.assert_allclose(finite_gamma_put, gamma(*args),atol=1e-4, rtol=1e-5)

def test_vega_finite_difference():
    #vega is rate of change of option price compared to volatility ∂V/∂σ
    h = 1e-4*sigma
    V_down_call = bs_price_call(S, K, T, r, sigma-h)
    V_up_call = bs_price_call(S, K, T, r, sigma+h)
    V_down_put = bs_price_put(S, K, T, r, sigma-h) 
    V_up_put = bs_price_put(S, K, T, r, sigma+h)
    #Take derivative
    finite_vega_call = (V_up_call-V_down_call)/(2*h)
    finite_vega_put = (V_up_put-V_down_put)/(2*h)
    #Testing
    np.testing.assert_allclose(finite_vega_call, vega(*args),atol=1e-6)
    np.testing.assert_allclose(finite_vega_put, vega(*args),atol=1e-6)
    
def test_theta_finite_difference():
    #theta is rate of change of option price compared to time Θ=-∂V/∂T
    h = 1e-4*T
    V_down_call = bs_price_call(S, K, T-h, r, sigma)
    V_up_call = bs_price_call(S, K, T+h, r, sigma)
    V_down_put = bs_price_put(S, K, T-h, r, sigma) 
    V_up_put = bs_price_put(S, K, T+h, r, sigma)
    #Take derivative
    finite_theta_call = -(V_up_call-V_down_call)/(2*h)
    finite_theta_put = -(V_up_put-V_down_put)/(2*h)
    #Testing
    np.testing.assert_allclose(finite_theta_call, theta_call(*args),atol=1e-5)
    np.testing.assert_allclose(finite_theta_put, theta_put(*args),atol=1e-5)
    
def test_rho_finite_difference():
    #rho is rate of change of option price compared to risk free rate ρ=∂V/∂r
    h = 1e-6
    V_down_call = bs_price_call(S, K, T, r-h, sigma)
    V_up_call = bs_price_call(S, K, T, r+h, sigma)
    V_down_put = bs_price_put(S, K, T, r-h, sigma) 
    V_up_put = bs_price_put(S, K, T, r+h, sigma)
    #Take derivative
    finite_rho_call = (V_up_call-V_down_call)/(2*h)
    finite_rho_put = (V_up_put-V_down_put)/(2*h)
    #Testing
    np.testing.assert_allclose(finite_rho_call, rho_call(*args),atol=1e-6)
    np.testing.assert_allclose(finite_rho_put, rho_put(*args),atol=1e-6)

def test_greeks_parity():
    #delta parity
    d_lhs = delta_call(*args) - delta_put(*args)
    d_rhs = 1 
    np.testing.assert_allclose(d_lhs, d_rhs, atol=1e-10)
    #theta parity
    t_lhs = theta_call(*args) - theta_put(*args)
    t_rhs = -r*K*np.exp(-r*T) 
    np.testing.assert_allclose(t_lhs, t_rhs, atol=1e-10)
    #rho parity
    r_lhs = rho_call(*args) - rho_put(*args)
    r_rhs = T*K*np.exp(-r*T)
    np.testing.assert_allclose(r_lhs, r_rhs, atol=1e-10)

def test_monte_carlo_call():
    #MC price should land within 3 standard errors of b-s, cases 8 and 9 skipped (degenerate for MC)
    n = 1_000_000
    for i in range(7):
        C, SE = mc_price_call_se(S[i], K[i], T[i], r[i], sigma[i], n, seed=20)
        exact = bs_price_call(S[i], K[i], T[i], r[i], sigma[i])
        assert abs(C - exact) < 3*SE

def test_monte_carlo_put():
    #same check for puts
    n = 1_000_000
    for i in range(7):
        P, SE = mc_price_put_se(S[i], K[i], T[i], r[i], sigma[i], n, seed=20)
        exact = bs_price_put(S[i], K[i], T[i], r[i], sigma[i])
        assert abs(P - exact) < 3*SE
    
def test_implied_vol_call():
    market_price_call  = bs_price_call(*args)
    for i in range(len(S)):                     
        if i == 7: #case 8 skipped: with near-zero σ the price sits on its lower bound, so σ can't be recovered
            continue
        imp_call_sigma = implied_vol_call(market_price_call[i], S[i], K[i], T[i], r[i])
        np.testing.assert_allclose(imp_call_sigma, sigma[i], atol=1e-6)
        
def test_implied_vol_put():
    market_price_put = bs_price_put(*args)
    for i in range(len(S)):                     
        if i == 7: #case 8 skipped: with near-zero σ the price sits on its lower bound, so σ can't be recovered
            continue
        imp_put_sigma = implied_vol_put(market_price_put[i], S[i], K[i], T[i], r[i])
        np.testing.assert_allclose(imp_put_sigma, sigma[i], atol=1e-6)