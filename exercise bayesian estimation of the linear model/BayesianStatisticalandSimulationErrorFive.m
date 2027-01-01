% Exercise - Competing Limits: Statistical Error vs. Monte Carlo Error

%% 1. Aim of the exercise

% The aim of this exercise is to illustrate how statistical estimation
% error and Monte Carlo approximation error interact as the sample size
% increases. Using a simple linear regression model, the exercise compares
% the average absolute estimation errors of the OLS estimator, the exact
% Bayesian posterior mean, and MCMC posterior mean approximations. The
% number of post-burn-in MCMC draws is either fixed or increases
% logarithmically, with the square root of the sample size, or linearly
% with sample size. The simulations examine how these choices affect total
% estimation error and its square-root-N-scaled behavior, distinguishing
% the statistical uncertainty due to sampling from the additional error due
% to finite MCMC simulation.

%% 2. Initialize MATLAB environment

% Clear workspace, command window, and open figures
clear;
clc;
close all;

%% 3. Model and Simulation Settings

% 3.1. Set random seed for reproducibility
rng(1);

% 3.2. Set true regression coefficient
beta_true = 0.5;

% 3.3. Set error standard deviation
sigma = 1.0;

% 3.4. Specify prior mean
m0 = 0;

% 3.5. Specify prior variance
v0 = 1;

% 3.6. Specify sample sizes for comparison
N_grid = [100, 250, 500, 1000, 1500, 2000, 3000];

% 3.7. Determine number of sample sizes
nN = length(N_grid);

% 3.8. Specify number of Monte Carlo replications per sample size
M = 5000;

% 3.9. Specify number of burn-in iterations
burn_in = 300;

% 3.10. Specify fixed number of post-burn-in MCMC draws
R_fixed = 5; % Fixed small R so the (1 + IF/R) inflation is clearly visible

%% 4. Initialize Storage for Average Absolute Estimation Errors

% 4.1. Initialize storage for OLS estimation errors
mae_ols = zeros(nN, 1);

% 4.2. Initialize storage for exact posterior mean estimation errors
mae_post = zeros(nN, 1);

% 4.3. Initialize storage for fixed-R MCMC estimation errors
mae_fixed = zeros(nN, 1);

% 4.4. Initialize storage for logarithmic-R MCMC estimation errors
mae_log = zeros(nN, 1);

% 4.5. Initialize storage for square-root-R MCMC estimation errors
mae_sqrt = zeros(nN, 1);

% 4.6. Initialize storage for linear-R MCMC estimation errors
mae_lin = zeros(nN, 1);

%% 5. Display Simulation Settings

% 5.1. Display simulation heading
fprintf(['--- MCMC Step 4: Competing Errors Across N and R ' ...
    '(M = %d reps) ---\n'], M);

% 5.2. Display column headings
fprintf('%6s | %4s %4s %4s %5s | %7s %7s | %7s %7s %7s %7s\n', ...
        'N', 'Rfix', 'Rlog', 'Rsq', 'Rlin', 'OLS', 'Post', ...
        'FixR', 'LogN', 'SqrtN', 'LinN');

% 5.3. Display separator
fprintf('%s\n', repmat('-', 1, 78));

%% 6. Monte Carlo Simulation Across Sample Sizes

% Loop over sample sizes
for j = 1:nN

    % Select sample size
    N = N_grid(j);

    % Define number of draws under logarithmic growth
    R_log = ceil(log(N));

    % Define number of draws under square-root growth
    R_sqrt = round(sqrt(N));

    % Define number of draws under linear growth
    R_lin = N;

    % Determine maximum number of post-burn-in draws
    R_max = R_lin;

    % Generate explanatory variables for M independent datasets
    X = randn(N, M);

    % Generate normally distributed regression errors
    Eps = sigma * randn(N, M);

    % Generate dependent variables
    Y = beta_true * X + Eps;

    % Compute sum of squared explanatory variables
    Sxx = sum(X.^2, 1)';

    % Compute sum of cross-products between x and y
    Sxy = sum(X .* Y, 1)';

    % Compute sum of squared dependent variables
    Syy = sum(Y.^2, 1)';

    % Compute exact OLS estimates
    beta_ols = Sxy ./ Sxx;

    % Compute exact posterior variances
    v_post = 1 ./ (1/v0 + Sxx / sigma^2);

    % Compute exact posterior means
    beta_post = v_post .* (m0/v0 + Sxy / sigma^2);

    % Compute exact posterior standard deviations
    sd_post = sqrt(v_post);

    % Specify adaptive random-walk proposal standard deviations
    step_size = 2.4 * sd_post;

    % Define vectorized log posterior density up to an additive constant
    log_post = @(b) -0.5 / sigma^2 * ...
        (Syy - 2 * b .* Sxy + (b.^2) .* Sxx) - 0.5 / ...
        v0 * (b - m0).^2;

    % Initialize all Markov chains at the prior mean
    curr_b = m0 * ones(M, 1);

    % Evaluate log posterior densities at initial states
    curr_lp = log_post(curr_b);

    % Run burn-in iterations
    for r = 1:burn_in

        % Generate candidate parameter values
        prop = curr_b + step_size .* randn(M, 1);

        % Evaluate log posterior densities at candidate values
        prop_lp = log_post(prop);

        % Apply Metropolis acceptance rule
        acc = log(rand(M, 1)) < (prop_lp - curr_lp);

        % Update accepted parameter values
        curr_b(acc) = prop(acc);

        % Update corresponding log posterior densities
        curr_lp(acc) = prop_lp(acc);

    end

    % Initialize cumulative sum of post-burn-in MCMC draws
    running_sum = zeros(M, 1);

    % Initialize storage for fixed-R MCMC estimates
    b_fixed = zeros(M, 1);

    % Initialize storage for logarithmic-R MCMC estimates
    b_log = zeros(M, 1);

    % Initialize storage for square-root-R MCMC estimates
    b_sqrt = zeros(M, 1);

    % Initialize storage for linear-R MCMC estimates
    b_lin = zeros(M, 1);

    % Run post-burn-in iterations using common random numbers
    for r = 1:R_max

        % Generate candidate parameter values
        prop = curr_b + step_size .* randn(M, 1);

        % Evaluate log posterior densities at candidate values
        prop_lp = log_post(prop);

        % Apply Metropolis acceptance rule
        acc = log(rand(M,1)) < (prop_lp - curr_lp);

        % Update accepted parameter values
        curr_b(acc) = prop(acc);

        % Update corresponding log posterior densities
        curr_lp(acc) = prop_lp(acc);

        % Update cumulative sum of MCMC draws
        running_sum = running_sum + curr_b;

        % Compute MCMC estimates under fixed-R rule
        if r == R_fixed

            b_fixed = running_sum / r;

        end

        % Compute MCMC estimates under logarithmic-R rule
        if r == R_log

            b_log = running_sum / r;

        end

        % Compute MCMC estimates under square-root-R rule
        if r == R_sqrt

            b_sqrt = running_sum / r;

        end

        % Compute MCMC estimates under linear-R rule
        if r == R_lin

            b_lin = running_sum / r;

        end

    end

    % Compute average absolute OLS estimation error
    mae_ols(j) = mean(abs(beta_ols - beta_true));

    % Compute average absolute exact posterior mean estimation error
    mae_post(j) = mean(abs(beta_post - beta_true));

    % Compute average absolute fixed-R MCMC estimation error
    mae_fixed(j) = mean(abs(b_fixed - beta_true));

    % Compute average absolute logarithmic-R MCMC estimation error
    mae_log(j) = mean(abs(b_log - beta_true));

    % Compute average absolute square-root-R MCMC estimation error
    mae_sqrt(j) = mean(abs(b_sqrt - beta_true));

    % Compute average absolute linear-R MCMC estimation error
    mae_lin(j) = mean(abs(b_lin - beta_true));

    % Display estimation results for current sample size
    fprintf(['%6d | %4d %4d %4d %5d | %7.4f %7.4f | %7.4f %7.4f ' ...
        '%7.4f %7.4f\n'], ...
            N, R_fixed, R_log, R_sqrt, R_lin, ...
            mae_ols(j), mae_post(j), mae_fixed(j), mae_log(j), ...
            mae_sqrt(j), mae_lin(j));

end

%% 7. Competing Limits: Statistical Error vs. Monte Carlo Error

% Create figure for unscaled and scaled estimation errors
figure('Position',[100 100 1000 1000]);

% Retain multiple plots on current axes
hold on

% Plot fixed-R MCMC estimation error in red
plot(N_grid, mae_fixed, 'LineStyle', '-', ...
    'Color', [1.000 0.000 0.000], ...
    'DisplayName', sprintf('Fixed: R = %d', R_fixed));

% Plot logarithmic-R MCMC estimation error in orange
plot(N_grid, mae_log, 'LineStyle', '-', ...
    'Color', [0.850 0.325 0.098], ...
    'DisplayName','Slow growth: R = \lceil ln(N) \rceil');

% Plot square-root-R MCMC estimation error in light blue
plot(N_grid,mae_sqrt,'LineStyle','-', ...
    'Color', [0.000 0.447 0.741], ...
    'DisplayName','Moderate growth: R = \surdN');

% Plot linear-R MCMC estimation error in dark blue
plot(N_grid, mae_lin, 'LineStyle', '-', ...
    'Color', [0.000 0.000 0.500], ...
    'DisplayName','Fast growth: R = N');

% Plot exact posterior mean estimation error in black
plot(N_grid,mae_post,'LineStyle','-', ...
    'Color', [0.000 0.000 0.000], ...
    'DisplayName','Exact posterior mean');

% Plot exact OLS estimation error in green
plot(N_grid, mae_ols, 'LineStyle', '-', ...
    'Color', [0.000 0.600 0.000], ...
    'DisplayName', 'Exact OLS');

% Label horizontal axis
xlabel('Sample size (N)');

% Label vertical axis
ylabel('Average absolute distance \beta_{MCMC} and \beta_{True}');

% Set horizontal axis limits
xlim([0 max(N_grid)]);

% Set vertical axis limits
ylim([0 max(mae_fixed) * 1.1]);

% Display legend
legend('show');

% Release current axes
hold off

% Add figure title
title(['Fig. 8. Average Absolute Estimation Error: Statistical vs. ' ...
    'Monte Carlo Error'], ...
    'FontSize', 11, 'FontWeight', 'bold');

%% 8. Square-Root-N-Scaled Average Absolute Estimation Error

% Create figure
figure('Position',[100 100 1000 1000]);

% Retain multiple plots on current axes
hold on

% Compute square root of sample sizes
sqrtN = sqrt(N_grid)';

% Compute theoretical asymptotic OLS mean absolute error
asymp_mae = sqrt(2 / pi) * sigma;

% Plot scaled fixed-R MCMC estimation error in red
plot(N_grid,sqrtN .* mae_fixed, 'LineStyle', '-', ...
    'Color', [1.000 0.000 0.000], ...
    'DisplayName',sprintf('Fixed: R = %d',R_fixed));

% Plot scaled logarithmic-R MCMC estimation error in orange
plot(N_grid, sqrtN .* mae_log, 'LineStyle', '-', ...
    'Color', [0.850 0.325 0.098], ...
    'DisplayName', 'Slow growth: R = \lceil ln(N) \rceil');

% Plot scaled square-root-R MCMC estimation error in light blue
plot(N_grid,sqrtN .* mae_sqrt, 'LineStyle', '-', ...
    'Color', [0.000 0.447 0.741], ...
    'DisplayName','Moderate growth: R = \surdN');

% Plot scaled linear-R MCMC estimation error in dark blue
plot(N_grid,sqrtN .* mae_lin, 'LineStyle', '-', ...
    'Color', [0.000 0.000 0.500], ...
    'DisplayName','Fast growth: R = N');

% Plot scaled exact posterior mean estimation error in black
plot(N_grid,sqrtN .* mae_post, 'LineStyle', '-', ...
    'Color', [0.000 0.000 0.000], ...
    'DisplayName','Exact posterior mean');

% Plot theoretical asymptotic OLS limit in green
yline(asymp_mae, 'LineStyle', '-', ...
    'Color', [0.000 0.600 0.000], ...
    'DisplayName',sprintf('Asymptotic OLS limit (%.2f)', asymp_mae));

% Label horizontal axis
xlabel('Sample size (N)');

% Label vertical axis
ylabel('\surdN-scaled average absolute distance');

% Set horizontal axis limits
xlim([0 max(N_grid)]);

% Set vertical axis limits
ylim([0.65 max(sqrtN .* mae_fixed) * 1.15]);

% Display legend
legend('show');

% Release current axes
hold off

% Add overall figure title
sgtitle(['Fig. 9. Competing Limits: Statistical Error vs. ' ...
    'Monte Carlo Error'], ...
    'FontSize', 11, 'FontWeight', 'bold');
