% Exercise - Bayesian Updating and Bernstein-von Mises

%% 1. Aim of the exercise

% The aim of this exercise is to illustrate Bayesian updating in a simple
% linear regression model. It examines how the prior distribution and
% likelihood combine to determine the posterior distribution and how,
% as the sample size increases, the posterior concentrates around the
% normalized likelihood and the influence of the prior diminishes.

%% 2. Initialize MATLAB environment

% Clear workspace, command window, and open figures
clear;
clc;
close all;

%% 3. Model and Prior Specification

% 3.1. Set true regression coefficient
beta_true = 0.5;

% 3.2. Set error standard deviation
sigma = 1.0;

% 3.3. Define normal probability density function
normal_pdf = @(grid,mu,sd) (1 ./ (sd * sqrt(2*pi))) .* ...
    exp(-0.5 * ((grid - mu) ./ sd).^2);

%% 4. Bayesian Updating and Bernstein-von Mises

% 4.1. Set random seed for reproducibility
rng(2);

% 4.2. Specify sample sizes for comparison
N_grid = [10, 50, 100, 500];

% 4.3. Specify maximum sample size for generating nested datasets
N_max = 1000; % Kept at 1000 so rng(2) reproduces the exact same N = 10 sample

% 4.4. Generate standard normal explanatory variables
x_all = randn(N_max, 1);

% 4.5. Generate normally distributed regression errors
eps_all = sigma * randn(N_max, 1);

% 4.6. Generate dependent variable
y_all = beta_true * x_all + eps_all;

% 4.7. Specify prior mean
m0_bvm = 0;

% 4.8. Specify prior variance
v0_bvm = 0.25; % sd = 0.50

% 4.9. Define evaluation grid for probability density functions
x_axis = linspace(-2.0, 2.0, 600);

% 4.10. Evaluate prior probability density
y_prior = normal_pdf(x_axis, m0_bvm, sqrt(v0_bvm));

% 4.11. Determine number of sample sizes
nN = length(N_grid);

% 4.12. Initialize storage for exact posterior densities
y_post = zeros(nN, length(x_axis));

% 4.13. Initialize storage for normalized likelihood densities
y_freq = zeros(nN, length(x_axis));

% 4.14. Initialize storage for prior weights
p_wt = zeros(nN, 1);

% 4.15. Display simulation parameters
fprintf(['Bayes Rule & Bernstein-von Mises (True beta = %.2f, ' ...
    'Prior mean = %.2f) \n'], ...
        beta_true, m0_bvm);

% 4.16. Compute posterior and normalized likelihood distributions across sample sizes
for j = 1:nN

    % Select sample size
    Nj = N_grid(j);
    
    % Extract explanatory variables for current sample size
    xj = x_all(1:Nj);
    
    % Extract dependent variable for current sample size
    yj = y_all(1:Nj);
    
    % Compute sum of squared explanatory variables
    Sxx_j = sum(xj.^2);
    
    % Compute sum of cross-products
    Sxy_j = sum(xj .* yj);
    
    % Compute OLS estimate
    b_ols = Sxy_j / Sxx_j;
    
    % Compute standard deviation of normalized likelihood
    sd_ols = sigma / sqrt(Sxx_j);
    
    % Compute exact posterior variance
    v_j = 1 / (1/v0_bvm + Sxx_j / sigma^2);
    
    % Compute exact posterior mean
    b_post = v_j * (m0_bvm/v0_bvm + Sxy_j / sigma^2);
    
    % Compute exact posterior standard deviation
    sd_j = sqrt(v_j);
    
    % Compute percentage weight assigned to prior mean
    p_wt(j) = 100 * (v_j / v0_bvm);
    
    % Evaluate exact posterior density
    y_post(j,:) = normal_pdf(x_axis, b_post, sd_j);
    
    % Evaluate normalized likelihood density
    y_freq(j,:) = normal_pdf(x_axis, b_ols, sd_ols);
    
    % Display estimation results for current sample size
    fprintf(['N = %4d | OLS = %.4f (sd=%.4f) | ' ...
        'Post = %.4f (sd=%.4f) | Prior weight = %.1f%%\n'], ...
            Nj, b_ols, sd_ols, b_post, sd_j, p_wt(j));

end

%% 5. Bayesian Updating: Prior, Likelihood, and Posterior (N = 10)

% Create figure for Bayesian updating
figure('Position',[100 100 1000 1000]);

% Retain multiple plots on current axes
hold on

% Plot prior probability density
plot(x_axis, y_prior, ...
    'Color',[0.850 0.200 0.200], ...
    'DisplayName', 'Prior N(0, 0.5^2)');

% Plot exact posterior density
plot(x_axis,y_post(1,:), ...
    'Color',[0.000 0.000 0.000], ...
    'DisplayName', sprintf('Exact posterior (N = %d)', N_grid(1)));

% Plot normalized likelihood density
plot(x_axis,y_freq(1,:), ...
    'Color',[0.930 0.550 0.150], ...
    'DisplayName','Normalized likelihood (OLS)');

% Mark true regression coefficient
xline(beta_true, ...
    'Color', [0.000 0.000 0.000], ...
    'DisplayName', 'True \beta = 0.50', ...
    'LineStyle', ':');

% Label horizontal axis
xlabel('\beta');

% Label vertical axis
ylabel('Density');

% Set horizontal axis limits
xlim([-2.0 2.0]);

% Display legend
legend('show');

% Release current axes
hold off

% Add figure title
title(['Fig. 1. Bayesian Updating: Prior, Likelihood, ' ...
    'and Posterior (N = 10)'], ...
    'FontSize', 11, 'FontWeight', 'bold');

%% 6. Posterior Tightening and Bernstein-von Mises

% Create figure for posterior concentration across sample sizes
figure('Position',[100 100 1000 1000]);

% Retain multiple plots on current axes
hold on

% Plot prior probability density in red
plot(x_axis, y_prior, ...
    'Color', [0.850 0.200 0.200], ...
    'DisplayName', 'Prior N(0, 0.5^2)');

% Plot exact posterior density for N = 10 in light blue
plot(x_axis, y_post(1,:), ...
    'Color', [0.600 0.800 1.000], ...
    'DisplayName', sprintf('Exact posterior (N = %d)', N_grid(1)));

% Plot exact posterior density for N = 50 in medium blue
plot(x_axis, y_post(2,:), ...
    'Color', [0.300 0.600 1.000], ...
    'DisplayName', sprintf('Exact posterior (N = %d)', N_grid(2)));

% Plot exact posterior density for N = 100 in blue
plot(x_axis, y_post(3,:), ...
    'Color', [0.000 0.000 1.000], ...
    'DisplayName', sprintf('Exact posterior (N = %d)', N_grid(3)));

% Plot exact posterior density for N = 500 in dark blue
plot(x_axis, y_post(4,:), ...
    'Color', [0.000 0.000 0.500], ...
    'DisplayName', sprintf('Exact posterior (N = %d)', N_grid(4)));

% Plot normalized likelihood density for N = 500 in dashed orange
plot(x_axis, y_freq(4,:), ':', ...
    'Color', [0.930 0.550 0.150], ...
    'DisplayName', sprintf('Normalized likelihood (OLS, N = %d)', ...
    N_grid(4)));

% Mark true regression coefficient with a black dotted vertical line
xline(beta_true, ...
    'LineStyle', ':', ...
    'Color', [0.000 0.000 0.000], ...
    'DisplayName', 'True \beta = 0.50');

% Label horizontal axis
xlabel('\beta');

% Label vertical axis
ylabel('Density');

% Set horizontal axis limits
xlim([-2.0 2.0]);

% Display legend
legend('show');

% Release current axes
hold off

% Add figure title
title('Fig. 2. Posterior Tightening and Bernstein-von Mises', ...
    'FontSize', 11, 'FontWeight', 'bold');
