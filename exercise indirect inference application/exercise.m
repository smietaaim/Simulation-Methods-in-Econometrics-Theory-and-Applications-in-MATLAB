% Exercise – Understanding indirect inference

%% 1. Aim of the exercise

% Demonstrate indirect inference by estimating the parameters of a
% continuous-time Geometric Brownian Motion (GBM) process using a
% discrete-time Euler auxiliary model.

%% 2. Initialize MATLAB environment

% Clear workspace, command window, and open figures
clear;
clc;
close all;

%% 3. Set simulation parameters

% 3.1. Set random seed
rng(1);

% 3.2. Number of simulated datasets
N_sim = 100;

% 3.3. True GBM parameters: drift (mu) and volatility (sigma)
theta_true = [0.20;0.50];

% 3.4. Initial value of the process
y0 = 10;

% 3.5. Discrete sample size
T = 150;

% 3.6. Discretization sub-steps per unit time interval
m = 10;

% 3.7. Weight matrix for objective function (2x2 identity matrix)
W = eye(2);

%% 4. Simulate Geometric Brownian Motion process

% 4.1. Define fine time step
dt_true = 1 / (m * 10);

% 4.2. Determine total number of fine simulation steps
total_steps_true = T * m * 10;

% 4.3. Generate standard normal innovations
Z_obs = random("Normal",0,1,[total_steps_true,1]);

% 4.4. Compute log-normal increments
log_inc_obs = (theta_true(1) - 0.5 * theta_true(2)^2) * dt_true ...
    + theta_true(2) * sqrt(dt_true) * Z_obs;

% 4.5. Generate fine-step continuous-time GBM path
y_fine_obs = y0 * exp(cumsum(log_inc_obs));

% 4.6. Sub-sample the process at discrete integer time points
y = [y0;y_fine_obs((m * 10):(m * 10):end)];

%% 5. Plot simulated data

% Plot discretely observed Geometric Brownian Motion series
figure('Position',[100 100 1000 1000]);
plot(0:T,y)
title('Fig. 1. Simulated Geometric Brownian Motion process');
xlabel('Time (t)');
ylabel('y_t');

%% 6. Define auxiliary model estimation function

% See the function file auxiliary.m.

%% 7. Estimate auxiliary model on simulated data

% Discrete Euler auxiliary estimates from GBM data
beta_hat = auxiliary(y);

%% 8. Define indirect inference objective function

% See the function file objective.m.

%% 9. Estimate the parameters of the complex model using II

% 9.1. Generate common random numbers (CRN) for smooth optimization
Z_sim = random("Normal",0,1,[T*m,N_sim]);

% 9.2. Initial guess for [mu; sigma]
theta_initial = [0.15;0.40];

% 9.3. Lower and upper parameter bounds for [mu; sigma]
lb = [-1.00;0.01];
ub = [ 1.00;2.00];

% 9.4. Optimization settings
options = optimoptions('fmincon', ...
    'Algorithm','sqp', ...
    'Diagnostics','off', ...
    'Display','iter-detailed', ...
    'MaxIterations',100, ...
    'MaxFunctionEvaluations',200, ...
    'OptimalityTolerance',1e-5, ...
    'StepTolerance',1e-5, ...
    'SpecifyObjectiveGradient',false);

% 9.5. Optimize to find theta that minimizes the objective function Q
theta_estimated = fmincon(@(theta) ...
    objective(theta,Z_sim,m,y0,W,beta_hat),theta_initial, ...
    [],[],[],[],lb,ub,[],options);

%% 10. Simulate auxiliary estimates and Jacobian for Wald test

% 10.1. Preallocate matrix to store auxiliary estimates from simulations
beta_hat_sim = NaN(2,N_sim);

% 10.2. Define fine time step
dt = 1 / m;

% 10.3. Generate standard normal innovations for Wald simulations
Z_wald = random("Normal",0,1,[T*m,N_sim]);

% 10.4. Compute log-normal increments at estimated parameters
log_inc_wald = (theta_estimated(1) - ...
    0.5 * theta_estimated(2)^2) * dt + ...
    theta_estimated(2) * sqrt(dt) * Z_wald;

% 10.5. Generate fine-step simulated GBM paths
y_fine_wald = y0 * exp(cumsum(log_inc_wald,1));

% 10.6. Sub-sample simulated paths at discrete integer time points
y_sim_wald = [repmat(y0,1,N_sim);y_fine_wald(m:m:end,:)];

% 10.7. Estimate auxiliary parameters across all simulated paths
for i = 1:N_sim
    beta_hat_sim(:,i) = auxiliary(y_sim_wald(:,i));
end

% 10.8. Set step size for central finite differences
eps_fd = 1e-4;

% 10.9. Preallocate 2x2 Jacobian matrix of the binding function
J = NaN(2,2);

% 10.10. Compute Jacobian of the binding function via finite differences
for k = 1:2
    step = zeros(2,1);
    step(k) = eps_fd;
    [~, beta_plus]  = objective(theta_estimated + ...
        step,Z_sim,m,y0,W,beta_hat);
    [~, beta_minus] = objective(theta_estimated - ...
        step,Z_sim,m,y0,W,beta_hat);
    J(:,k) = (beta_plus - beta_minus) / (2 * eps_fd);
end

%% 11. Compute Wald statistic and critical value

% 11.1. Covariance matrix of simulated auxiliary estimates
Sigma_beta = cov(beta_hat_sim');

% 11.2. Asymptotic covariance matrix of the II estimator
Var_theta = (1 + 1/N_sim) * (J \ Sigma_beta / J');

% 11.3. Difference between estimated and true parameter vectors
diff_theta = theta_estimated - theta_true;

% 11.4. Joint Wald statistic
wald_statistic = diff_theta' * (Var_theta \ diff_theta);

% 11.5. Display estimated parameters
disp(['Estimated theta (mu, sigma): ',num2str(theta_estimated')]);

% 11.6. Display estimated parameters and Wald statistic
disp(['Wald statistic: ',num2str(wald_statistic)]);

% 11.7. Degrees of freedom (2 parameters)
df = 2;

% 11.8. Critical value from chi-squared distribution
chisq_critical_value = chi2inv(0.95,df);

% 11.9. Hypothesis test
if wald_statistic > chisq_critical_value
    disp(['Reject the null hypothesis: ' ...
        'The parameters are significantly different.']);
else
    disp(['Fail to reject the null hypothesis: ' ...
        'The parameters are not significantly different.']);
end

%% 12. Simulation stability and the shape of the objective function

% 12.1. Range of candidate drift (mu) values
mu_grid = linspace(-0.2,0.6,100);

% 12.2. Preallocate for objective values
Q_values = zeros(size(mu_grid));

% 12.3. Loop over candidate mu values using common random numbers
for i = 1:length(mu_grid)
    theta_cand = [mu_grid(i); theta_estimated(2)];
    Q_values(i) = objective(theta_cand,Z_sim,m,y0,W,beta_hat);
end

%% 13. Plot objective function

% 13.1. Plot objective function over candidate drift values
figure('Position',[100 100 1000 1000]);
plot(mu_grid,Q_values);
title('Fig. 2. Objective function Q(\mu, \sigma_{hat}) vs. candidate \mu');
xlabel('\mu (candidate)');
ylabel('Q(\mu, \sigma_{hat})');
