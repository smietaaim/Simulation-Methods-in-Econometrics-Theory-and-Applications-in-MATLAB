% Exercise - Understanding the binding function in indirect inference

%% 1. Aim of the exercise

% The aim of this exercise is to illustrate how the binding function
% maps the structural parameter theta of the MA(1) model,
%
%               y_t = u_t + theta * u_(t-1),
%
% to the auxiliary parameter beta of the AR(1) model,
%
%               y_t = beta * y_(t-1) + e_t,
%
% and how increasing the number of simulation paths reduces simulation
% error in approximating the binding function.

%% 2. Initialize MATLAB environment

% Clear workspace, command window, and open figures
clear;
clc;
close all;

%% 3. Define simulation parameters

% 3.1. Set the random number seed
rng(2);

% 3.2. Specify the sample size
T = 100;

% 3.3. Specify the number of simulation paths for the binding function
R_curve = 1000;

% 3.4. Define the structural parameter grid within the invertible region
theta_grid = linspace(-0.95,0.95,39);

% 3.5. Determine the number of structural parameter values
N_theta = length(theta_grid);

% 3.6. Specify the true structural parameter
theta_0 = 0.5;

% 3.7. Compute the theoretical binding value at theta_0
b_true_0 = theta_0 / (1 + theta_0^2);

% 3.8. Define the simulation-draw grid
R_grid = [1,10,100,1000];

% 3.9. Determine the number of simulation-draw scenarios
N_R = length(R_grid);

% 3.10. Determine the maximum number of simulation paths
R_max = max(R_grid);

% 3.11. Specify the number of Monte Carlo replications
N_mc = 500;

%% 4. Construct the binding function

% 4.1. Generate common random numbers
u_common = randn(T + 1,R_curve);

% 4.2. Preallocate storage for the single-path auxiliary estimates
beta_bar_R1 = NaN(1,N_theta);

% 4.3. Preallocate storage for the averaged auxiliary estimates
beta_bar_R1000 = NaN(1,N_theta);

% 4.4. Simulate the binding function across structural parameter values
for k = 1:N_theta

    % Select the current structural parameter
    theta = theta_grid(k);

    % Simulate the MA(1) structural model
    y_sim = u_common(2:end,:) + theta * u_common(1:end-1,:);

    % Construct the dependent variable for the AR(1) auxiliary model
    y_curr = y_sim(2:end,:);

    % Construct the lagged regressor for the AR(1) auxiliary model
    y_lag = y_sim(1:end-1, :);

    % Estimate the AR(1) auxiliary parameter by OLS for each path
    beta_hat_r = sum(y_curr .* y_lag,1) ./ sum(y_lag.^2,1);

    % Store the auxiliary estimate from the first simulation path
    beta_bar_R1(k) = beta_hat_r(1);

    % Store the average auxiliary estimate across all simulation paths
    beta_bar_R1000(k) = mean(beta_hat_r);

end

% 4.5. Compute the theoretical asymptotic binding function
b_theoretical = theta_grid ./ (1 + theta_grid.^2);

%% 5. Examine simulation convergence

% 5.1. Preallocate storage for Monte Carlo auxiliary estimates
beta_bar_mc = NaN(N_mc,N_R);

% 5.2. Simulate auxiliary estimates across Monte Carlo replications
for mc = 1:N_mc

    % Generate innovations for the simulated MA(1) processes
    u_mc = randn(T + 1,R_max);

    % Simulate the MA(1) model at the true structural parameter
    y_mc = u_mc(2:end,:) + theta_0 * u_mc(1:end-1,:);

    % Construct the dependent variable for the AR(1) auxiliary model
    y_curr = y_mc(2:end,:);

    % Construct the lagged regressor for the AR(1) auxiliary model
    y_lag = y_mc(1:end-1,:);

    % Estimate the AR(1) auxiliary parameter by OLS for each path
    beta_r_all = sum(y_curr .* y_lag,1) ./ sum(y_lag.^2,1);

    % Compute average auxiliary estimates for alternative draw counts
    for j = 1:N_R

        % Select the current number of simulation paths
        R = R_grid(j);

        % Average the auxiliary estimates across the first R paths
        beta_bar_mc(mc, j) = mean(beta_r_all(1:R));

    end

    % Store the running average from the first Monte Carlo replication
    if mc == 1
        cum_beta_bar = cumsum(beta_r_all) ./ (1:R_max);
    end

end

% 5.3. Compute the mean absolute simulation error across replications
mae_sim_R = mean(abs(beta_bar_mc - mean(beta_bar_mc(:,end))),1);

%% 6. Plot the binding function

% Create the figure
figure('Position',[100 100 1000 1000]);
% Retain existing plots when adding new curves
hold on
% Plot the theoretical binding function
plot(theta_grid,b_theoretical, ...
'Color',[1.000 0.000 0.000], ...
    'DisplayName','Theoretical b(\theta) = \theta / (1 + \theta^2)');
% Plot the simulated binding function with R = 1000
plot(theta_grid,beta_bar_R1000, ...
    'Color',[0.000 0.000 0.000], ...
    'DisplayName','Simulated \beta_R(\theta) with R = 1,000');
% Plot the simulated binding function with R = 1
plot(theta_grid,beta_bar_R1, ...
    'Color',[0.500 0.500 0.500], ...
    'DisplayName','Simulated \beta_R(\theta) with R = 1');
% Plot the vertical reference line at the true structural parameter theta_0
plot([theta_0,theta_0],[-0.55,b_true_0],':', ...
    'Color',[0.000 0.000 0.000], ...
    'DisplayName','True structural parameter \theta_0');
% Plot the horizontal reference line at the true binding value b(theta_0)
plot([-1,theta_0],[b_true_0,b_true_0],':', ...
    'Color',[0.000 0.000 0.000], ...
    'DisplayName','True binding value b(\theta_0)');
% Mark the point (theta_0, b(theta_0))
plot(theta_0,b_true_0,'.', ...
    'Color',[0.000 0.000 0.000], ...
    'DisplayName', ...
    sprintf('Point (\\theta_0 = %.1f, b(\\theta_0) = %.2f)', ...
    theta_0,b_true_0), ...
    'MarkerSize',16);
% Set the x-axis limits
xlim([-1 1]);
% Set the y-axis limits
ylim([-0.55 0.55]);
% Add title
title('Fig. 1. The binding function: \theta \rightarrow b(\theta)');
% Add x-axis label
xlabel('Structural parameter \theta');
% Add y-axis label
ylabel('Auxiliary parameter b(\theta)');
% Display the legend
legend('show','Location','north');
% Release the current figure
hold off

%% 7. Plot simulation convergence as R increases

% Create the figure
figure('Position',[100 100 1000 1000]);
% Retain existing plots when adding new curves
hold on
% Get the current axes
ax = gca;
% Plot the running average of simulated auxiliary estimates
plot(1:R_max,cum_beta_bar, ...
    'Color',[0.000 0.000 0.000], ...
    'DisplayName','Running average \beta_R(\theta_0)');
% Highlight the evaluated simulation-draw counts
plot(R_grid,cum_beta_bar(R_grid),'.', ...
    'DisplayName','Evaluated at R \in \{1, 10, 100, 1000\}', ...
    'Color',[1.000 0.000 0.000], ...
    'MarkerSize',16);
% Plot the estimated finite-sample expected auxiliary parameter
yline(mean(beta_bar_mc(:,end)),':', ...
    'DisplayName', ...
    sprintf('Finite-sample target \\approx %.3f', ...
    mean(beta_bar_mc(:,end))), ...
    'Color',[0.000 0.447 0.741]);
% Set logarithmic scale and axis ticks
set(gca,'XScale','log', ...
        'XMinorTick','off', ...
        'XTick',R_grid, ...
        'XTickLabel',{'1','10','100','1000'});
% Set the x-axis limits
xlim([1 R_max]);
% Add title and axis labels
title('Fig. 2. Simulation convergence as R increases');
xlabel('Number of simulation paths (R)');
ylabel('Simulated auxiliary estimate \beta_R(\theta_0)');
% Display the legend
legend('show');
% Release the current figure
hold off
