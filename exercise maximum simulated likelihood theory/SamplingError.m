% Exercise - Understanding sampling error in ML estimation

%% 1. Aim of the exercise 

% The aim of this exercise is to illustrate how the estimation error of the
% ML estimator decreases as the sample size increases and compares the
% observed convergence pattern with theoretical benchmark rates.

%% 2. Initialize MATLAB environment

% Clear workspace, command window, and open figures
clear;
clc;
close all;

%% 3. Define simulation parameters

% 3.1. Set the random number seed
rng(1); 

% 3.2. Define the sample-size grid
% N_grid = [100,1000,10000,25000,50000];
N_grid = [100,200,500,1000,2000,5000,10000,15000,25000,35000,50000];

% 3.3. Determine the number of sample-size scenarios
N_scenarios = length(N_grid);

% 3.4. Specify the number of Monte Carlo replications
N_sim = 100; 

% 3.5. Specify the true parameter vector
Beta = [0.5;0.5];

% 3.6. Configure the ML estimation routine
options = optimset('Algorithm','sqp','Display','off');

% 3.7. Specify starting values for ML estimation
Beta_initial = [0;0];

% 3.8. Set parameter bounds for optimization
lb = [-10;-10];
ub = [10;10];

% 3.9. Preallocate storage for the estimated slope coefficient
Beta_hat_1_sim = NaN(N_sim,N_scenarios);

%% 4. Monte Carlo simulation and ML estimation

% Loop over sample sizes
for j = 1:N_scenarios
    % Select the current sample size
    N = N_grid(j);
    % Display simulation progress
    fprintf('Exact ML for sample size N = %d (%d of %d)...\n', ...
        N,j,N_scenarios);
    % Loop over Monte Carlo replications
    for i = 1:N_sim
        % Generate the regressor matrix
        x_0 = ones(N,1);
        x_1 = randn(N,1);
        X = [x_0,x_1];
        % Simulate binary outcome data
        [y,~] = SimulateLogit(X,Beta);
        % Estimate parameters by maximum likelihood
        Beta_hat_ML = fmincon(@(parameters) ...
            LogitLikelihood(parameters,y,X), ...
            Beta_initial,[],[],[],[],lb,ub,[],options);
        % Store the estimated slope coefficient
        Beta_hat_1_sim(i,j) = Beta_hat_ML(2);
    end
end

%% 5. Construct empirical errors and theoretical convergence curves

% 5.1. Calculate the average absolute estimation error
mean_abs_error = mean(abs(Beta_hat_1_sim - Beta(2)),1);

% 5.2. Create a continuous sample-size grid for plotting
N_continuous = linspace(min(N_grid),max(N_grid),500);

% 5.3. Scale the root-N decay curve
root_scaling_constant = mean_abs_error(1) * sqrt(N_grid(1));

% 5.4. Compute the root-N decay curve
root_N_rate = root_scaling_constant ./ sqrt(N_continuous);

% 5.5. Scale the 1/N decay curve
N_scaling_constant = mean_abs_error(1) * N_grid(1);

% 5.6. Compute the 1/N decay curve
N_rate = N_scaling_constant ./ N_continuous;

% 5.7. Scale the N^{-1/3} decay curve
cubic_scaling_constant = mean_abs_error(1) * (N_grid(1)^(1/3));

% 5.8. Compute the N^{-1/3} decay curve
cubic_N_rate = cubic_scaling_constant ./ (N_continuous.^(1/3));

%% 6. Compare empirical and theoretical convergence rates

% Create the convergence-rate figure
figure('Position',[100 100 1000 1000]);
hold on
% Plot the empirical average absolute estimation error
plot(N_grid,mean_abs_error,'LineStyle','-', ...
    'Color',[0.000 0.000 0.000], ...
    'MarkerFaceColor',[0.000 0.000 0.000], ...
    'MarkerSize',6, ...
    'DisplayName','Empirical ML error');
% Plot the theoretical root-N curve
plot(N_continuous,root_N_rate,'LineStyle',':', ...
    'Color',[0.000 0.447 0.741], ...
    'DisplayName','Theoretical rate: 1/\surd{N}');
% Plot the theoretical 1/N curve
plot(N_continuous,N_rate,'LineStyle',':', ...
    'Color',[1.000 0.000 0.000], ...
    'DisplayName','Theoretical rate: 1/N');
% Plot the theoretical N^{-1/3} curve
plot(N_continuous,cubic_N_rate,'LineStyle',':', ...
    'Color',[0.850 0.325 0.098], ...
    'DisplayName','Theoretical rate: 1/N^{1/3}');
% Add the figure title and axis labels
title('Fig. 1. Sampling error and convergence of the ML estimator');
xlabel('Sample size');
ylabel('Distance between the ML estimate and the true parameter');
% Display the legend
legend('show');
% Force x-axis limits
xlim([min(N_grid) max(N_grid)])
% Release the current figure
hold off
