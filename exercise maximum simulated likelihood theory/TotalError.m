% Exercise - Understanding competing sources of error in MSL estimation

%% 1. Aim of the exercise 

% The aim of this exercise is to illustrate how sampling error and
% simulation error jointly determine the accuracy of the MSL estimator.
% Different growth rules for the number of simulation draws (R) are
% compared to evaluate consistency and asymptotic equivalence to ML.

%% 2. Initialize MATLAB environment

% Clear workspace, command window, and open figures
clear;
clc;
close all;

%% 3. Define simulation parameters

% 3.1. Set the random number seed
rng(4); 

% 3.2. Define grid of sample sizes
N_grid = [100,250,500,1000,1500,2000,3000];

% 3.3. Determine the number of sample-size scenarios
N_scenarios = length(N_grid);

% 3.4. Specify the number of Monte Carlo replications
N_sim = 1000; 

% 3.5. Specify the true parameter vector
Beta = [0.5;0.5];

% 3.6. Set fmincon options: Adams et al., Section 4.1
options = optimset('Algorithm','sqp', ...
    'DiffMinChange',1e-2, ...
    'TolX',1e-5, ...
    'TolFun',1e-5, ...
    'Display','off');

% 3.7. Specify starting values for estimation
Beta_initial = [0;0];

% 3.8. Set parameter bounds for optimization
lb = [-10;-10];
ub = [10;10];

% 3.9. Preallocate storage for exact ML estimation errors
abs_error_ML = NaN(N_sim,N_scenarios);

% 3.10. Preallocate storage for MSL estimation errors (fixed R = 10)
abs_error_R_fixed = NaN(N_sim,N_scenarios);

% 3.11. Preallocate storage for MSL estimation errors 
% (R proportional to N^(1/4))
abs_error_R_slow = NaN(N_sim,N_scenarios);

% 3.12. Preallocate storage for MSL estimation errors (R = sqrt(N))
abs_error_R_borderline = NaN(N_sim,N_scenarios);

% 3.13. Preallocate storage for MSL estimation errors (R = N)
abs_error_R_fast = NaN(N_sim,N_scenarios);

%% 4. Monte Carlo simulation and estimation

% Loop over sample-size scenarios
for j = 1:N_scenarios
    % Select the current sample size
    N = N_grid(j);
    % Define R for each growth rule at sample size N
    R_A = 10;                            
    R_B = round(10 * (N / 100)^(1/4)); % Makes sure it starts at 10
    R_C = round(sqrt(N));                
    R_D = N;
    % Determine the maximum number of draws required
    R_max = max([R_A,R_B,R_C,R_D]); 
    % Display simulation progress
    fprintf('Running N = %d (R_A=%d, R_B=%d, R_C=%d, R_D=%d)...\n', ...
            N,R_A,R_B,R_C,R_D);
    parfor sim = 1:N_sim
        % Generate the true dataset
        x_0 = ones(N,1);
        x_1 = randn(N,1);
        X = [x_0,x_1];
        % Generate the true dataset
        [y,~] = SimulateLogit(X,Beta);
        % Estimate Exact ML
        Beta_hat_ML = fmincon(@(p) ...
            LogitLikelihood(p,y,X), ...
            Beta_initial,[],[],[],[],lb,ub,[],options);
        % Store the ML estimation error
        abs_error_ML(sim,j) = abs(Beta_hat_ML(2) - Beta(2));
        % Pre-draw the pool of simulation shocks in single precision
        u = rand(N,R_max,'single'); 
        % Transform uniform draws to logistic disturbances
        mu_all = log(u ./ (1 - u));
        % Estimate MSL under each of the 4 rules for R
        % Fixed: R = 10
        neg_mu_fixed = sort(-mu_all(:,1:R_A)',1);
        % Estimate MSL under fixed simulation draws
        Beta_hat_fixed = fmincon(@(p) ...
            LogitSimulatedLikelihood(p,y,X,neg_mu_fixed), ...
            Beta_initial,[],[],[],[],lb,ub,[],options);
        abs_error_R_fixed(sim,j) = abs(Beta_hat_fixed(2) - Beta(2));
        % Slow growth: R ~ N^(1/4)
        neg_mu_slow = sort(-mu_all(:,1:R_B)',1);
        Beta_hat_slow = fmincon(@(p) ...
            LogitSimulatedLikelihood(p,y,X,neg_mu_slow), ...
            Beta_initial,[],[],[],[],lb,ub,[],options);
        abs_error_R_slow(sim,j) = abs(Beta_hat_slow(2) - Beta(2));
        % Borderline growth: R = sqrt(N)
        neg_mu_borderline = sort(-mu_all(:,1:R_C)',1);
        Beta_hat_borderline = fmincon(@(p) ...
            LogitSimulatedLikelihood(p,y,X,neg_mu_borderline), ...
            Beta_initial,[],[],[],[],lb,ub,[],options);
        abs_error_R_borderline(sim,j) = ...
            abs(Beta_hat_borderline(2) - Beta(2));
        % Fast growth: R = N
        neg_mu_fast = sort(-mu_all', 1);
        Beta_hat_fast = fmincon(@(p) ...
            LogitSimulatedLikelihood(p,y,X,neg_mu_fast), ...
            Beta_initial,[],[],[],[],lb,ub,[],options);
        abs_error_R_fast(sim,j) = abs(Beta_hat_fast(2) - Beta(2));
    end
end

%% 5. Compute average absolute estimation error across replications

% 5.1. Compute the average absolute ML estimation error
mean_error_ML = mean(abs_error_ML,1);

% 5.2. Compute the average absolute MSL estimation error (fixed R = 10)
mean_error_fixed = mean(abs_error_R_fixed,1);

% 5.3. Compute the average absolute MSL estimation error 
% (R proportional to N^(1/4))
mean_error_slow = mean(abs_error_R_slow,1);

% 5.4. Compute the average absolute MSL estimation error (R = sqrt(N))
mean_error_borderline = mean(abs_error_R_borderline,1);

% 5.5. Compute the average absolute MSL estimation error (R = N)
mean_error_fast = mean(abs_error_R_fast,1);

%% 6. Compare competing sources of error

% Plot
figure('Position',[100 100 1000 1000]);
hold on
plot(N_grid,mean_error_fixed,'LineStyle','-', ...
    'Color',[0.850 0.325 0.098], ...
    'DisplayName', ...
    'Fixed: R = 10; inconsistent');
plot(N_grid,mean_error_slow,'LineStyle','-', ...
    'Color',[1.000 0.000 0.000], ...
    'DisplayName', ...
    'Slow growth: R\proptoN^{1/4}; consistent, inefficient');
plot(N_grid,mean_error_borderline,'LineStyle','-', ...
    'Color',[0.301 0.745 0.933], ...
    'DisplayName', ...
    'Borderline: R = \surd{N}; consistent, inefficient');
plot(N_grid,mean_error_fast,'LineStyle','-', ...
    'Color',[0.000 0.000 1.000], ...
    'DisplayName', ...
    'Fast growth: R = N; asymptotically equivalent to ML');
plot(N_grid,mean_error_ML,'LineStyle','-', ...
    'Color',[0.000 0.000 0.000], ...
    'DisplayName','Exact ML: no simulation error');
title(['Fig. 3. Competing errors in MSL: ' ...
    'Sampling error vs. simulation error']);
xlabel('Sample size');
ylabel(['Average absolute difference between the MSL estimate and ' ...
    'the true parameter']);
legend('show');
hold off
