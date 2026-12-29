function beta_hat = auxiliary(y)
%AUXILIARY Estimate discrete-time Euler auxiliary parameters from a
%   time series.
%   BETA_HAT = AUXILIARY(Y) fits the discrete-time Euler approximation
%   y_t - y_{t-1} = beta_1 * y_{t-1} + beta_2 * y_{t-1} * e_t to the 
%   input series Y and returns a 2-by-1 vector BETA_HAT = 
%   [beta_1; beta_2], where beta_1 is the drift proxy and beta_2 is the 
%   volatility proxy.
%
%   Input:
%       y        - (T+1)-by-1 vector of discretely observed process 
%                  values
%
%   Output:
%       beta_hat - 2-by-1 vector of auxiliary parameter estimates 
%                  [beta_1; beta_2]
%
%   See also OBJECTIVE, MAIN.

%% 1. Compute discrete relative returns (y_t - y_{t-1}) / y_{t-1}
returns = diff(y) ./ y(1:end-1);

%% 2. Estimate auxiliary drift parameter (sample mean of returns)
beta_1 = mean(returns);

%% 3. Estimate auxiliary volatility parameter (std. dev. of returns)
beta_2 = std(returns);

%% 4. Combine estimates into a 2x1 auxiliary parameter vector
beta_hat = [beta_1; beta_2];

end