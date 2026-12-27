% Exercise - Consistency of the indirect inference estimator

%% 1. Aim of the exercise

% The aim of this exercise is to illustrate the consistency of the
% indirect inference estimator as the sample size T increases, using
% an MA(1) structural model,
%
%                 y_t = u_t + theta * u_(t-1),
%
% with theta_0 = 0.5, and an AR(1) auxiliary model,
%
%                 y_t = beta * y_(t-1) + e_t,
%
% with the theoretical binding value b(theta_0) = 0.4.

%% 2. Initialize MATLAB environment

% Clear workspace, command window, and open figures
clear;
clc;
close all;

%% 3. Define simulation parameters

% 3.1. Set the random number seed
rng(1);

% 3.2. Specify the true structural parameter
theta_0 = 0.5;

% 3.3. Compute the theoretical binding value at theta_0
b_theta0 = theta_0 / (1 + theta_0^2);

% 3.4. Define the sample-size grid
T_grid = [50,100,250,500,1000,5000];

% 3.5. Determine the number of sample-size scenarios
N_T = length(T_grid);

% 3.6. Specify the number of simulation paths
R = 10;

% 3.7. Specify the number of Monte Carlo replications
N_sim = 1000;

% 3.8. Preallocate storage for auxiliary parameter estimates
beta_hat_mc = NaN(N_sim, N_T);

% 3.9. Preallocate storage for structural parameter estimates
theta_ii_mc = NaN(N_sim, N_T);

% 3.10. Configure the optimization routine
opts_fmin = optimset('TolX', 1e-5, 'Display', 'off');

%% 4. Monte Carlo simulation and indirect inference estimation

% Loop over sample sizes
for k = 1:N_T

    % Select the current sample size
    T = T_grid(k);

    % Display simulation progress
    fprintf('Running Sample Size T = %d (%d of %d)...\n',T,k,N_T);

    % Loop over Monte Carlo replications
    for sim = 1:N_sim

        % Generate innovations for the observed MA(1) process
        u_obs = randn(T + 1,1);

        % Simulate the observed MA(1) structural model
        y_obs = u_obs(2:end) + theta_0 * u_obs(1:end-1);

        % Construct the dependent variable for the AR(1) auxiliary model
        y_curr = y_obs(2:end);

        % Construct the lagged regressor for the AR(1) auxiliary model
        y_lag = y_obs(1:end-1);

        % Estimate the AR(1) auxiliary parameter by OLS
        beta_hat_T = (y_curr' * y_lag) / (y_lag' * y_lag);

        % Store the estimated auxiliary parameter
        beta_hat_mc(sim, k) = beta_hat_T;

        % Generate common random numbers for indirect inference estimation
        u_sim = randn(T + 1,R);

        % Construct the current innovations u_t
        u0 = u_sim(3:T+1,:);

        % Construct the lagged innovations u_(t-1)
        u1 = u_sim(2:T,:);

        % Construct the twice-lagged innovations u_(t-2)
        u2 = u_sim(1:T-1,:);

        % Compute the cross-product sum of u_t and u_(t-1)
        sum_u0_u1 = sum(u0 .* u1,1);

        % Compute the sum of squared u_(t-1)
        sum_u1_sq = sum(u1 .* u1,1);

        % Compute the cross-product sum of u_t and u_(t-2)
        sum_u0_u2 = sum(u0 .* u2,1);

        % Compute the cross-product sum of u_(t-1) and u_(t-2)
        sum_u1_u2 = sum(u1 .* u2,1);

        % Compute the sum of squared u_(t-2)
        sum_u2_sq = sum(u2 .* u2,1);

        % Estimate theta by minimizing the indirect inference objective
        % Q(theta) over the interval [-0.99, 0.99]
        theta_ii_mc(sim,k) = ...
            fminbnd(@(th) ...
            IndirectInferenceObjective(th, ...
            beta_hat_T, ...
            sum_u0_u1,sum_u1_sq,sum_u0_u2,sum_u1_u2,sum_u2_sq), ...
            -0.99,0.99,opts_fmin);

    end
end

%% 5. Compute estimation statistics

% 5.1. Compute the Monte Carlo mean of the auxiliary estimates
mean_beta = mean(beta_hat_mc,1);

% 5.2. Compute the mean absolute error of the auxiliary estimates
mae_beta_gap = mean(abs(beta_hat_mc - b_theta0),1);

% 5.3. Compute the root mean squared error of the auxiliary estimates
rmse_beta_gap = sqrt(mean((beta_hat_mc - b_theta0).^2,1));

% 5.4. Compute the Monte Carlo mean of the indirect inference estimates
mean_theta_ii = mean(theta_ii_mc,1);

% 5.5. Compute the standard deviation of the indirect inference estimates
std_theta_ii = std(theta_ii_mc,0,1);

% 5.6. Compute the mean absolute error of the indirect inference estimates
mae_theta_ii = mean(abs(theta_ii_mc - theta_0),1);

% 5.7. Compute the root mean squared error of the indirect inference estimates
rmse_theta_ii = sqrt(mean((theta_ii_mc - theta_0).^2,1));

%% 6. Plot consistency of the indirect inference estimator

% Create the figure
figure('Position',[100 100 1000 1000]);
% Retain existing plots when adding new curves
hold on
% Plot the empirical mean plus or minus one standard deviation
fill([T_grid, fliplr(T_grid)], ...
    [mean_theta_ii + ...
    std_theta_ii,fliplr(mean_theta_ii - std_theta_ii)], ...
    [0.301 0.745 0.933], ...
    'FaceAlpha',0.25, ...
    'EdgeColor','none', ...
    'DisplayName','Empirical \pm 1 std. dev.');
% Plot the Monte Carlo mean of the indirect inference estimates
plot(T_grid,mean_theta_ii, ...
    'Color',[0.000 0.000 0.000], ...
    'DisplayName','Sample mean of \theta_{II}');
% Plot the horizontal reference line at the true structural parameter
yline(theta_0,':', ...
    'Color',[1.000 0.000 0.000], ...
    'DisplayName',sprintf('True parameter \\theta_0 = %.2f',theta_0));
% Set the logarithmic x-axis scale
set(gca,'XScale','log', ...
        'XMinorTick','off', ...
        'XTick',T_grid);
% Set the x-axis limits to the sample-size range
xlim([min(T_grid) max(T_grid)]);
% Set the y-axis limits
ylim([0.15 0.85]);
% Add title
title('Fig. 1. Structural consistency');
% Add x-axis label
xlabel('Sample size (T)');
% Add y-axis label
ylabel('Indirect inference estimate \theta_{II}');
% Display the legend
legend('show');
% Release the current figure
hold off

%% 7. Plot convergence of auxiliary and structural estimation errors

% Create the figure
figure('Position',[100 100 1000 1000]);
% Retain existing plots when adding new curves
hold on
% Plot the root mean squared error of the structural estimator
plot(T_grid,rmse_theta_ii, ...
    'Color',[0.000 0.000 0.000], ...
    'DisplayName','Structural RMSE: \theta_{II}, \theta_0');
% Plot the mean absolute error of the structural estimator
plot(T_grid,mae_theta_ii, ...
    'Color',[1.000 0.000 0.000], ...
    'DisplayName','Structural MAE: \theta_{II}, \theta_0');
% Plot the mean absolute error of the auxiliary estimator
plot(T_grid,mae_beta_gap, ...
    'Color',[0.000 0.447 0.741], ...
    'DisplayName','Auxiliary MAE: \beta_T, b(\theta_0)');
% Plot the horizontal reference line at zero estimation error
yline(0,':', ...
    'Color',[0.500 0.500 0.500]);
% Set the logarithmic x-axis scale and major ticks
set(gca,'XScale','log', ...
        'XMinorTick','off', ...
        'XTick',T_grid);
% Set the x-axis limits to the sample-size range
xlim([min(T_grid) max(T_grid)]);
% Add title
title('Fig. 2. Error decay toward zero');
% Add x-axis label
xlabel('Sample size (T)');
% Add y-axis label
ylabel('Estimation error');
% Display the legend
legend('show');
% Release the current figure
hold off

%% 8. Save simulation results for the next exercise

% Save simulation results for subsequent analysis
save('Results.mat', ...
    'T_grid','theta_0','b_theta0', ...
    'beta_hat_mc','theta_ii_mc','R','N_sim');
