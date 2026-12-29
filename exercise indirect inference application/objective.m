function [Q,beta_tilde] = objective(theta_candidate, ...
    Z_sim,m,y0,W,beta_hat)
%OBJECTIVE Compute the indirect inference quadratic objective function.
%   [Q,BETA_TILDE] = OBJECTIVE(THETA_CANDIDATE,Z_SIM,M,Y0,W,BETA_HAT)
%   simulates Geometric Brownian Motion (GBM) trajectories on a fine 
%   grid, sub-samples them at discrete intervals, estimates the 
%   auxiliary parameters on each simulated path, and returns the 
%   weighted quadratic distance Q between the observed auxiliary vector 
%   BETA_HAT and the average simulated auxiliary vector BETA_TILDE.
%
%   Inputs:
%       theta_candidate - 2-by-1 candidate structural parameter vector 
%                         [mu; sigma]
%       Z_sim           - (T*m)-by-N_sim matrix of standard normal 
%                         innovations (CRN)
%       m               - Scalar number of discretization sub-steps per 
%                         unit time
%       y0              - Scalar initial value of the GBM process
%       W               - 2-by-2 positive definite weight matrix
%       beta_hat        - 2-by-1 vector of auxiliary estimates from 
%                         observed data
%
%   Outputs:
%       Q               - Scalar weighted quadratic objective function 
%                         value
%       beta_tilde      - 2-by-1 average simulated auxiliary parameter 
%                         vector
%
%   See also AUXILIARY, MAIN.

%% 1. Extract candidate drift (mu) and volatility (sigma)
mu = theta_candidate(1);
sigma = theta_candidate(2);

%% 2. Determine fine time step and number of simulation paths
[total_steps, N_sim] = size(Z_sim);
dt = 1 / m;

%% 3. Simulate fine-step Geometric Brownian Motion paths using CRN
log_increments = (mu - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z_sim;
log_paths = cumsum(log_increments, 1);
y_fine = y0 * exp(log_paths);

%% 4. Sub-sample paths at discrete integer observation points
y_sim = [repmat(y0, 1, N_sim); y_fine(m:m:end, :)];

%% 5. Estimate auxiliary parameters across all simulated datasets
beta_hat_sim = NaN(2, N_sim);
for i = 1:N_sim
    beta_hat_sim(:, i) = auxiliary(y_sim(:, i));
end

%% 6. Compute average auxiliary estimate across simulations
beta_tilde = mean(beta_hat_sim, 2);

%% 7. Calculate the weighted quadratic distance between estimates
Q = (beta_hat - beta_tilde)' * W * (beta_hat - beta_tilde);

end