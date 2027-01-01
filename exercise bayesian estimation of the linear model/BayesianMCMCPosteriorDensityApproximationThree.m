% Exercise - MCMC Posterior Density Approximation

%% 1. Aim of the exercise

% The aim of this exercise is to illustrate how Random-Walk Metropolis
% sampling approximates the exact posterior distribution in a Bayesian
% simple linear regression model as the number of post-burn-in MCMC draws
% increases. Empirical kernel density estimates are compared with the known
% analytical posterior, and posterior mean approximation errors are
% reported for different numbers of draws.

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
b_grid = linspace(beta_post - 4 * sd_post, beta_post + 4 * sd_post, 400);

% 6.3. Evaluate exact posterior density
y_exact = normal_pdf(b_grid, beta_post, sd_post);

% 6.4. Compare posterior approximations across MCMC sample sizes
for k = 1:length(R_grid)
    
    % Select number of MCMC draws
    R = R_grid(k);
    
    % Extract first R post-burn-in draws
    draws_k = post_draws(1:R);
    
    % Estimate posterior density using kernel density estimation
    f_kde = ksdensity(draws_k, b_grid);
    
    % Select subplot
    subplot(1, 3, k);
    
    % Obtain current axes properties
    ax = gca;
    
    % Retain multiple plots on current axes
    hold on
    
    % Plot empirical posterior density in red
    plot(b_grid, f_kde, ...
        'Color', [1.000 0.000 0.000], ...
        'DisplayName', 'Empirical KDE of MCMC draws');
    
    % Plot exact analytical posterior density in black
    plot(b_grid,y_exact, ...
        'Color', [0.000 0.000 0.000], ...
        'DisplayName', 'Exact posterior density');
    
    % Mark exact posterior mean in black
    xline(beta_post, ...
        'Color', [0.000 0.000 0.000], ...
        'DisplayName', 'Exact posterior mean', ...
        'LineStyle', ':');
    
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
sgtitle('Fig. 5. MCMC Approximation of the Exact Posterior Density (N = 100)', ...
    'FontSize', 11, 'FontWeight', 'bold');
