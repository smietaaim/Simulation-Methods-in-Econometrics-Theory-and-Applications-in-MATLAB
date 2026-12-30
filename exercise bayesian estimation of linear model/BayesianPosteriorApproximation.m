% Exercise - Posterior Density Approximation and Bernstein-von Mises

%% 1. Aim of the exercise

% The aim of this exercise is to illustrate two fundamental properties of
% Bayesian estimation using simulations based on a simple linear regression
% model. First, the exercise demonstrates how Markov Chain Monte Carlo
% (MCMC) methods approximate the exact posterior distribution as the number
% of simulation draws increases. Second, it illustrates Bayesian updating
% by examining how the prior distribution and likelihood combine to
% determine the posterior distribution. By increasing the sample size, the
% exercise demonstrates posterior concentration and the Bernstein-von Mises
% theorem, under which the posterior distribution approaches the normalized
% likelihood and the influence of the prior diminishes. Together, these
% simulations distinguish convergence of the MCMC approximation from the
% asymptotic behavior of the posterior distribution as the sample size
% increases.

%% 2. Initialize MATLAB environment

% Clear workspace, command window, and open figures
clear;
clc;
close all;

%% 3. Data Generation and Prior Specification

% 3.1. Set random seed for reproducibility
rng(1);

% 3.2. Set sample size
N = 100;

% 3.3. Set true regression coefficient
beta_true = 0.5;

% 3.4. Set error standard deviation
sigma = 1.0;

% 3.5. Generate standard normal explanatory variable
x = randn(N, 1);

% 3.6. Generate normally distributed regression errors
eps = sigma * randn(N, 1);

% 3.7. Generate dependent variable
y = beta_true * x + eps;

% 3.8. Specify prior mean
m0 = 0;

% 3.9. Specify prior variance
v0 = 1;

%% 4. Exact Analytical Posterior

% 4.1. Compute sum of squared explanatory variables
Sxx = sum(x.^2);

% 4.2. Compute sum of cross-products between explanatory and dependent variables
Sxy = sum(x .* y);

% 4.3. Compute exact posterior variance
v_post = 1 / (1/v0 + Sxx / sigma^2);

% 4.4. Compute exact posterior mean
beta_post = v_post * (m0/v0 + Sxy / sigma^2);

% 4.5. Compute exact posterior standard deviation
sd_post = sqrt(v_post);

% 4.6. Define normal probability density function
normal_pdf = @(grid,mu,sd) (1 ./ (sd * sqrt(2*pi))) .* ...
    exp(-0.5 * ((grid - mu) ./ sd).^2);

%% 5. Random-Walk Metropolis Sampling

% 5.1. Specify numbers of post-burn-in MCMC draws
R_grid = [100, 1000, 10000];

% 5.2. Determine maximum number of post-burn-in draws
R_max = max(R_grid);

% 5.3. Specify number of burn-in iterations
burn_in = 1500;

% 5.4. Compute total number of MCMC iterations
n_iter = burn_in + R_max;

% 5.5. Specify initial value of the Markov chain
beta_init = -100;

% 5.6. Specify standard deviation of random-walk proposal
step_size = 0.25;

% 5.7. Define log posterior density up to an additive constant
log_post = @(b) -0.5 / sigma^2 * sum((y - b * x).^2) ...
                - 0.5 / v0 * (b - m0)^2;

% 5.8. Initialize storage for Markov chain
chain = zeros(n_iter, 1);

% 5.9. Set initial state of Markov chain
chain(1) = beta_init;

% 5.10. Evaluate log posterior at initial state
curr_lp = log_post(chain(1));

% 5.11. Run Random-Walk Metropolis algorithm
for r = 2:n_iter

    % Generate candidate parameter value
    prop = chain(r - 1) + step_size * randn();

    % Evaluate log posterior at candidate value
    prop_lp = log_post(prop);

    % Apply Metropolis acceptance rule
    if log(rand()) < (prop_lp - curr_lp)

        % Accept candidate value
        chain(r) = prop;

        % Update current log posterior
        curr_lp = prop_lp;

    else

        % Reject candidate and retain previous state
        chain(r) = chain(r - 1);

    end
end

% 5.12. Discard burn-in iterations
post_draws = chain(burn_in + 1:end);

%% 6. MCMC Approximation of the Exact Posterior Density

% 6.1. Create figure for posterior density comparisons
figure('Position',[100 100 1200 450]);

% 6.2. Define evaluation grid around exact posterior mean
b_grid = linspace(beta_post - 4 * sd_post, beta_post + 4 * sd_post,400);

% 6.3. Evaluate exact posterior density
y_exact = normal_pdf(b_grid,beta_post,sd_post);

% 6.4. Compare posterior approximations across MCMC sample sizes
for k = 1:length(R_grid)

    % Select number of MCMC draws
    R = R_grid(k);

    % Extract first R post-burn-in draws
    draws_k = post_draws(1:R);

    % Estimate posterior density using kernel density estimation
    f_kde = ksdensity(draws_k, b_grid);

    % Select subplot
    subplot(1,3,k);

    % Obtain current axes properties
    ax = gca;

    % Retain multiple plots on current axes
    hold on

    % Plot empirical posterior density in red
    plot(b_grid,f_kde, ...
        'Color',[1.000 0.000 0.000], ...
        'DisplayName','Empirical KDE of MCMC draws');

    % Plot exact analytical posterior density in blue
    plot(b_grid,y_exact, ...
        'Color',[0.000 0.000 0.000], ...
        'DisplayName','Exact posterior density');

    % Mark exact posterior mean in black
    xline(beta_post, ...
        'Color',[0.000 0.000 0.000], ...
        'DisplayName','Exact posterior mean', ...
        'LineStyle',':');

    % Display MCMC sample size and absolute posterior mean approximation error
    title(sprintf('R = %d (|\\beta_{MCMC} - \\beta_{post}| = %.4f)', ...
        R, abs(mean(draws_k) - beta_post)));

    % Label horizontal axis
    xlabel('\beta');

    % Label vertical axis in first subplot
    if k == 1
        ylabel('Density');
    end

    % Set horizontal axis limits
    xlim([beta_post - 4 * sd_post beta_post + 4 * sd_post]);

    % Set vertical axis limits
    ylim([0 max(y_exact) * 1.35]);

    % Display legend in final subplot
    if k == 3
        legend('show');
    end

    % Release current axes
    hold off
end

% 6.5. Add overall figure title
sgtitle('Fig. 1. MCMC Approximation of the Exact Posterior Density (N = 100)', ...
    'FontSize',11,'FontWeight','bold');

%% 7. Bayesian Updating and Bernstein-von Mises

% 7.1. Set random seed for reproducibility
rng(2);

% 7.2. Specify sample sizes for comparison
N_grid = [10,50,100,500];

% 7.3. Specify maximum sample size for generating nested datasets
N_max = 1000; % Kept at 1000 so rng(2) reproduces the exact same N = 10 sample

% 7.4. Generate standard normal explanatory variables
x_all = randn(N_max, 1);

% 7.5. Generate normally distributed regression errors
eps_all = sigma * randn(N_max, 1);

% 7.6. Generate dependent variable
y_all = beta_true * x_all + eps_all;

% 7.7. Specify prior mean
m0_bvm = 0;

% 7.8. Specify prior variance
v0_bvm = 0.25; % sd = 0.50

% 7.9. Define evaluation grid for probability density functions
x_axis = linspace(-2.0, 2.0, 600);

% 7.10. Evaluate prior probability density
y_prior = normal_pdf(x_axis, m0_bvm, sqrt(v0_bvm));

% 7.11. Determine number of sample sizes
nN = length(N_grid);

% 7.12. Initialize storage for exact posterior densities
y_post = zeros(nN, length(x_axis));

% 7.13. Initialize storage for normalized likelihood densities
y_freq = zeros(nN, length(x_axis));

% 7.14. Initialize storage for prior weights
p_wt = zeros(nN, 1);

% 7.15. Display simulation parameters
fprintf('Bayes Rule & Bernstein-von Mises (True beta = %.2f, Prior mean = %.2f) \n', ...
        beta_true, m0_bvm);

% 7.16. Compute posterior and normalized likelihood distributions across sample sizes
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
    fprintf('N = %4d | OLS = %.4f (sd=%.4f) | Post = %.4f (sd=%.4f) | Prior weight = %.1f%%\n', ...
            Nj,b_ols,sd_ols,b_post,sd_j,p_wt(j));
end

%% 8. Bayesian Updating: Prior, Likelihood, and Posterior (N = 10)

% Create figure for Bayesian updating
figure('Position',[100 100 1000 1000]);
% Retain multiple plots on current axes
hold on
% Plot prior probability density
plot(x_axis, y_prior, ...
    'Color',[0.850 0.200 0.200], ...
    'DisplayName','Prior N(0, 0.5^2)');
% Plot exact posterior density
plot(x_axis,y_post(1,:), ...
    'Color',[0.000 0.000 0.000], ...
    'DisplayName',sprintf('Exact posterior (N = %d)',N_grid(1)));
% Plot normalized likelihood density
plot(x_axis,y_freq(1,:), ...
    'Color',[0.930 0.550 0.150], ...
    'DisplayName','Normalized likelihood (OLS)');
% Mark true regression coefficient
xline(beta_true, ...
    'Color',[0.000 0.000 0.000], ...
    'DisplayName','True \beta = 0.50', ...
    'LineStyle',':');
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
title('Fig. 2. Bayesian Updating: Prior, Likelihood, and Posterior (N = 10)', ...
    'FontSize',11,'FontWeight','bold');

%% 9. Posterior Tightening and Bernstein-von Mises

% Create figure for posterior concentration across sample sizes
figure('Position',[100 100 1000 1000]);
% Retain multiple plots on current axes
hold on
% Plot prior probability density in red
plot(x_axis,y_prior, ...
    'Color',[0.850 0.200 0.200], ...
    'DisplayName','Prior N(0, 0.5^2)');
% Plot exact posterior density for N = 10 in light blue
plot(x_axis,y_post(1,:), ...
    'Color',[0.600 0.800 1.000], ...
    'DisplayName',sprintf('Exact posterior (N = %d)',N_grid(1)));
% Plot exact posterior density for N = 50 in medium blue
plot(x_axis,y_post(2,:), ...
    'Color',[0.300 0.600 1.000], ...
    'DisplayName',sprintf('Exact posterior (N = %d)',N_grid(2)));
% Plot exact posterior density for N = 100 in blue
plot(x_axis,y_post(3,:), ...
    'Color',[0.000 0.000 1.000], ...
    'DisplayName',sprintf('Exact posterior (N = %d)',N_grid(3)));
% Plot exact posterior density for N = 500 in dark blue
plot(x_axis,y_post(4,:), ...
    'Color',[0.000 0.000 0.500], ...
    'DisplayName',sprintf('Exact posterior (N = %d)',N_grid(4)));
% Plot normalized likelihood density for N = 500 in dashed orange
plot(x_axis,y_freq(4,:),':', ...
    'Color',[0.930 0.550 0.150], ...
    'DisplayName',sprintf('Normalized likelihood (OLS, N = %d)',N_grid(4)));
% Mark true regression coefficient with a black dotted vertical line
xline(beta_true, ...
    'LineStyle',':', ...
    'Color',[0.000 0.000 0.000], ...
    'DisplayName','True \beta = 0.50');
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
title('Fig. 3. Posterior Tightening and Bernstein-von Mises', ...
    'FontSize',11,'FontWeight','bold');
