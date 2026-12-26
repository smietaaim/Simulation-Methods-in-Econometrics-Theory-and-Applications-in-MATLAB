% Exercise - Understanding simulation error in MSL estimation

%% 1. Aim of the exercise 

% The aim of this exercise is to illustrate simulation error in maximum
% simulated likelihood estimation.

%% 2. Initialize MATLAB environment

% Clear workspace, command window, and open figures
clear;
clc;
close all;

%% 3. Define simulation parameters

% 3.1. Set the random number seed
rng(1);

% 3.2. Define the sample-size grid
N_grid = [100,1000,10000];

% 3.3. Determine the number of sample-size scenarios
N_scenarios = length(N_grid);

% 3.4. Determine the maximum sample size
N_max = max(N_grid);

% 3.5. Define the simulation-draw grid
R_grid = [10,20,50,100,150,200,300,400,500,750,1000];

% 3.6. Determine the number of simulation-draw scenarios
R_scenarios = length(R_grid);

% 3.7. Determine the maximum number of simulation draws
R_max = max(R_grid);

% 3.8. Number of Monte Carlo replications
N_sim = 10; 

% 3.9. Specify the true parameter vector
Beta = [0.5;0.5];

% 3.10. Specify starting values for estimation
Beta_initial = [0;0];

% 3.11. Set parameter bounds for optimization
lb = [-10;-10];
ub = [10;10];

% 3.12. Configure the optimization routine
options = optimset('Algorithm','sqp', ...
    'DiffMinChange',1e-2, ...
    'Display','off');

%% 4. Monte Carlo simulation and MSL estimation

% 4.1. Preallocate storage for ML estimates
Beta_hat_1_ML_sim = NaN(N_sim,N_scenarios);

% 4.2. Preallocate storage for MSL estimates
Beta_hat_1_MSL_sim = NaN(N_sim,R_scenarios,N_scenarios);

% 4.3. Start the timer
tic

% 4.4. Loop over Monte Carlo replications
for i = 1:N_sim
    % Display simulation progress
    fprintf('Running Monte Carlo replication %d of %d...\n',i,N_sim);
    % Generate the regressor matrix for the largest sample size
    x_0 = ones(N_max,1);
    x_1 = randn(N_max,1);
    X_all = [x_0,x_1];
    % Simulate binary outcome data for the largest sample size
    [y_all,~] = SimulateLogit(X_all,Beta);
    % Generate the maximum number of simulation draws
    pd = makedist('Uniform','lower',0,'upper',1);
    u = random(pd,N_max,R_max)';
    % Transform uniform draws into logistic error draws
    neg_mu_all = -log(u ./ (1 - u));
    % Loop over sample-size scenarios
    for j = 1:N_scenarios
        % Select the current sample size
        N = N_grid(j);
        % Subset the data for the current sample size
        X = X_all(1:N,:);
        y = y_all(1:N);
        % Estimate parameters by maximum likelihood
        Beta_hat_ML = fmincon(@(parameters) ...
            LogitLikelihood(parameters,y,X), ...
            Beta_initial,[],[],[],[],lb,ub,[],options);
        % Store the estimated ML slope coefficient
        Beta_hat_1_ML_sim(i,j) = Beta_hat_ML(2);
        % Loop over simulation-draw scenarios
        for k = 1:R_scenarios
            % Select the current number of simulation draws
            R = R_grid(k);
            % Retain and sort the first R simulation draws for 
            % N observations
            neg_mu_sorted = sort(neg_mu_all(1:R,1:N),1);
            % Estimate parameters by maximum simulated likelihood
            Beta_hat_MSL = fmincon(@(parameters) ...
                LogitSimulatedLikelihood(parameters,y,X, ...
                neg_mu_sorted), ...
                Beta_initial,[],[],[],[],lb,ub,[],options);
            % Store the estimated MSL slope coefficient
            Beta_hat_1_MSL_sim(i,k,j) = Beta_hat_MSL(2);
        end
    end
end

% 4.5. Stop the timer
toc

%% 5. Calculate the average absolute simulation error

% Calculate the average absolute simulation error 
mean_simulation_error = squeeze(mean(abs(Beta_hat_1_MSL_sim - ...
    reshape(Beta_hat_1_ML_sim,N_sim,1,N_scenarios)),1));

%% 6. Visualize the average absolute simulation error

% Create the simulation-error figure
figure('Position',[100 100 1000 1000]);
hold on;
for j = 1:N_scenarios
    plot(R_grid,mean_simulation_error(:,j),'LineStyle','-', ...
        'DisplayName',sprintf('N = %d',N_grid(j)));
end
hold off;
title('Fig. 2. Simulation error of the MSL estimator');
xlabel('Number of simulation draws (R)');
ylabel('Average absolute difference between the MSL and ML estimates');
legend('show');
