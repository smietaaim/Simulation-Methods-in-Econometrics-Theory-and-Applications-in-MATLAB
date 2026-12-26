function Q = IndirectInferenceObjective(theta,beta_hat_T, ...
    sum_u0_u1,sum_u1_sq,sum_u0_u2,sum_u1_u2,sum_u2_sq)
% OBJECTIVE Compute the indirect inference objective function.
%
% Inputs:
%   theta       - Candidate structural parameter
%   beta_hat_T  - Auxiliary AR(1) estimate from observed data
%   sum_u0_u1   - Cross-product sum of u_t and u_(t-1)
%   sum_u1_sq   - Sum of squared u_(t-1)
%   sum_u0_u2   - Cross-product sum of u_t and u_(t-2)
%   sum_u1_u2   - Cross-product sum of u_(t-1) and u_(t-2)
%   sum_u2_sq   - Sum of squared u_(t-2)
%
% Output:
%   Q           - Squared distance between observed and simulated
%                 auxiliary estimates

% Compute the numerator of the simulated AR(1) OLS estimator
num = sum_u0_u1 + theta * (sum_u1_sq + sum_u0_u2) ...
    + theta^2 * sum_u1_u2;

% Compute the denominator of the simulated AR(1) OLS estimator
den = sum_u1_sq + 2 * theta * sum_u1_u2 ...
    + theta^2 * sum_u2_sq;

% Compute the auxiliary AR(1) estimate for each simulation path
beta_sim_r = num ./ den;

% Average the auxiliary estimates across simulation paths
beta_bar_R = mean(beta_sim_r);

% Compute the squared distance between observed and simulated estimates
Q = (beta_hat_T - beta_bar_R)^2;

end