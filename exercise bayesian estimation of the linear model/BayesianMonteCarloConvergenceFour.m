% Exercise - Monte Carlo Convergence Rates and Central Limit Theorem

%% 1. Aim of the exercise

% The aim of this exercise is to illustrate the convergence properties of
% Markov Chain Monte Carlo (MCMC) estimation in a Bayesian simple linear
% regression model. First, the exercise examines how the Monte Carlo
% approximation error decreases as the number of post-burn-in draws
% increases, demonstrating the characteristic convergence rate of order
% R^(-1/2). Second, it illustrates the Monte Carlo Central Limit Theorem by
% examining the distribution of scaled estimation errors across independent
% Markov chains. The exercise also demonstrates how serial dependence among
% MCMC draws increases the asymptotic variance relative to independent
% sampling from the posterior distribution.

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
x = randn(N,1);

% 3.6. Generate normally distributed regression errors
eps = sigma * randn(N,1);

% 3.7. Generate dependent variable
y = beta_true * x + eps;

% 3.8. Specify prior mean
m0 = 0;

% 3.9. Specify prior variance
v0 = 1;

%% 4. Exact Analytical Posterior

% 4.1. Compute sum of squared explanatory variables
Sxx = sum(x.^2);

% 4.2. Compute sum of cross-products of x and y
Sxy = sum(x .* y);

% 4.3. Compute sum of squared dependent variables
Syy = sum(y.^2);

% 4.4. Compute exact posterior variance
v_post = 1 / (1/v0 + Sxx / sigma^2);

% 4.5. Compute exact posterior mean
beta_post = v_post * (m0/v0 + Sxy / sigma^2);

% 4.6. Compute exact posterior standard deviation
sd_post = sqrt(v_post);

% 4.7. Define vectorized log posterior density up to an additive constant
log_post = @(b) -0.5 / sigma^2 * (Syy - 2 * b * Sxy + (b.^2) * Sxx) ...
                - 0.5 / v0 * (b - m0).^2;

% 4.8. Specify standard deviation of random-walk proposal
step_size = 0.25;

%% 5. Pilot Chain for Long-Run Variance Estimation

% 5.1. Set independent random seed for pilot chain
rng(42);

% 5.2. Specify number of post-burn-in pilot draws
R_pilot = 100000;

% 5.3. Specify number of pilot burn-in iterations
burn_p = 1000;

% 5.4. Initialize storage for pilot draws
pilot = zeros(R_pilot, 1);

% 5.5. Initialize pilot chain at prior mean
curr = m0;

% 5.6. Evaluate log posterior at initial state
curr_lp = log_post(curr);

% 5.7. Run Random-Walk Metropolis pilot chain
for r = 1:(burn_p + R_pilot)

    % Generate candidate parameter value
    prop = curr + step_size * randn();
    
    % Evaluate log posterior at candidate value
    prop_lp = log_post(prop);
    
    % Apply Metropolis acceptance rule
    if log(rand()) < (prop_lp - curr_lp)
    
        % Accept candidate value
        curr = prop;
        
        % Update current log posterior
        curr_lp = prop_lp;
    
    end

    % Store post-burn-in draws
    
    if r > burn_p
    
        pilot(r - burn_p) = curr;
    
    end
end

%% 6. Inefficiency Factor and Monte Carlo Variance

% 6.1. Center pilot draws around their sample mean
p_cent = pilot - mean(pilot);

% 6.2. Compute variance of centered pilot draws
p_var = sum(p_cent.^2) / R_pilot;

% 6.3. Specify maximum autocorrelation lag
max_lag = 100;

% 6.4. Initialize storage for sample autocorrelations
acf = zeros(max_lag,1);

% 6.5. Compute sample autocorrelations across lags
for k = 1:max_lag

    % Compute sample autocorrelation at lag k
    acf(k) = sum(p_cent(1:end-k) .* p_cent(1+k:end)) / (R_pilot * p_var);

end

% 6.6. Identify first non-positive sample autocorrelation
first_nonpos = find(acf <= 0, 1);

% 6.7. Compute inefficiency factor using truncated autocorrelation sum
if isempty(first_nonpos)

    % Use all autocorrelations if none is non-positive
    IF = 1 + 2 * sum(acf);

else

    % Truncate autocorrelation sum before first non-positive value
    IF = 1 + 2 * sum(acf(1:first_nonpos-1));

end

% 6.8. Compute Monte Carlo asymptotic standard deviation
sigma_MC = sd_post * sqrt(IF);

%% 7. Independent Random-Walk Metropolis Replications

% 7.1. Set random seed for independent MCMC replications
rng(100);

% 7.2. Specify number of independent Markov chains
M = 1000;

% 7.3. Specify number of burn-in iterations
burn_in = 500;

% 7.4. Specify numbers of post-burn-in MCMC draws
R_grid = [10, 100, 200, 500, 1000, 1500, 2000, 3000, 4000, 5000];

% 7.5. Determine maximum number of post-burn-in draws
R_max = max(R_grid);

% 7.6. Initialize all chains at prior mean
curr_b = zeros(M, 1);

% 7.7. Evaluate log posterior at initial states
curr_lp = log_post(curr_b);

% 7.8. Run burn-in iterations for all chains
for r = 1:burn_in

    % Generate candidate parameter values
    prop = curr_b + step_size * randn(M, 1);
    
    % Evaluate log posterior at candidate values
    prop_lp = log_post(prop);
    
    % Determine accepted proposals
    acc = log(rand(M, 1)) < (prop_lp - curr_lp);
    
    % Update accepted parameter values
    curr_b(acc) = prop(acc);
    
    % Update corresponding log posterior values
    curr_lp(acc) = prop_lp(acc);

end

%% 8. Post-Burn-In Monte Carlo Estimation

% 8.1. Initialize running sums of MCMC draws
running_sum = zeros(M, 1);

% 8.2. Initialize storage for MCMC posterior means
mc_means = zeros(M, length(R_grid));

% 8.3. Initialize index for selected MCMC sample sizes
grid_idx = 1;

% 8.4. Run post-burn-in MCMC iterations
for r = 1:R_max

    % Generate candidate parameter values
    prop = curr_b + step_size * randn(M, 1);
    
    % Evaluate log posterior at candidate values
    prop_lp = log_post(prop);
    
    % Determine accepted proposals
    acc = log(rand(M, 1)) < (prop_lp - curr_lp);
    
    % Update accepted parameter values
    curr_b(acc) = prop(acc);
    
    % Update corresponding log posterior values
    curr_lp(acc) = prop_lp(acc);
    
    % Update cumulative sums of MCMC draws
    running_sum = running_sum + curr_b;
    
    % Store MCMC posterior means at selected sample sizes
    if r == R_grid(grid_idx)
    
        % Compute running posterior means
        mc_means(:, grid_idx) = running_sum / r;
        
        % Advance to next MCMC sample size
        grid_idx = grid_idx + 1;
    
    end
end

%% 9. Monte Carlo Error and Diagnostics

% 9.1. Compute average absolute Monte Carlo error across independent chains
mae_mc = mean(abs(mc_means - beta_post), 1);

% 9.2. Compute scaled Monte Carlo errors at maximum number of draws
scaled_err = sqrt(R_max) * (mc_means(:, end) - beta_post);

% 9.3. Display simulation settings
fprintf('--- MCMC Step 3 Diagnostics (N = %d, M = %d chains) ---\n', N, M);

% 9.4. Display exact posterior standard deviation
fprintf('Exact posterior sd (i.i.d. benchmark) : %.4f\n', sd_post);

% 9.5. Display estimated inefficiency factor
fprintf('Estimated inefficiency factor (IF) : %.2f\n', IF);

% 9.6. Display theoretical Monte Carlo standard deviation
fprintf('Theoretical Monte Carlo sd (sigma_MC) : %.4f\n', sigma_MC);

% 9.7. Display empirical standard deviation of scaled Monte Carlo errors
fprintf('Empirical sd of sqrt(R)*(b_MCMC-b_p) : %.4f\n', std(scaled_err));

% 9.8. Display average absolute Monte Carlo error at R = 50
fprintf('MAE at R = 50 : %.4f\n', mae_mc(1));

% 9.9. Display average absolute Monte Carlo error at R = 5000
fprintf('MAE at R = 5000 : %.4f\n', mae_mc(end));

%% 10. Monte Carlo Convergence Rates

% Create figure for Monte Carlo convergence rates
figure('Position',[100 100 1000 1000]);
hold on

% Define smooth grid for theoretical convergence curves
R_smooth = linspace(R_grid(1), R_grid(end), 400);

% Compute reference convergence rate R^(-1/3)
curve_cube = mae_mc(1) * (R_grid(1) ./ R_smooth).^(1/3);

% Compute reference convergence rate R^(-1/2)
curve_sqrt = mae_mc(1) * (R_grid(1) ./ R_smooth).^(1/2);

% Compute reference convergence rate R^(-1)
curve_inv = mae_mc(1) * (R_grid(1) ./ R_smooth);

% Plot empirical Monte Carlo errors using a solid black line
plot(R_grid,mae_mc, 'LineStyle', '-', ...
    'Color', [0.000 0.000 0.000], ...
    'DisplayName', 'Empirical MCMC error');

% Plot theoretical convergence rate R^(-1/2) in blue
plot(R_smooth,curve_sqrt,'LineStyle',':', ...
    'Color', [0.000 0.447 0.741], ...
    'DisplayName', 'Theoretical rate: 1/\surd{R}');

% Plot theoretical convergence rate R^(-1) in red
plot(R_smooth,curve_inv,'LineStyle',':', ...
    'Color', [1.000 0.000 0.000], ...
    'DisplayName', 'Theoretical rate: 1/R');

% Plot theoretical convergence rate R^(-1/3) in orange
plot(R_smooth,curve_cube,'LineStyle',':', ...
    'Color', [0.850 0.325 0.098], ...
    'DisplayName', 'Theoretical rate: 1/R^{1/3}');

% Add the figure title and axis labels
title('Fig. 6. Monte Carlo convergence rates (N = 100)', ...
    'FontSize', 11, 'FontWeight', 'bold');
xlabel('Number of post-burn-in MCMC draws (R)');
ylabel('Average absolute distance between \beta_{MCMC} and \beta_{post}');

% Display the legend
legend('show');

% Force axis limits
xlim([0 R_max]);
ylim([0 max(mae_mc) * 1.12]);

% Release the current figure
hold off

%% 11. Monte Carlo Central Limit Theorem

% Create figure for Monte Carlo Central Limit Theorem
figure('Position',[100 100 1000 1000]);

% Retain multiple plots on current axes
hold on

% Define normal probability density function
normal_pdf = @(g, mu, sd) (1 ./ (sd * sqrt(2*pi))) .* ...
    exp(-0.5 * ((g - mu) ./ sd).^2);

% Define evaluation grid for scaled Monte Carlo errors
z_grid = linspace(-4*sigma_MC, 4*sigma_MC, 400);

% Estimate empirical density of scaled Monte Carlo errors
f_kde = ksdensity(scaled_err, z_grid);

% Evaluate theoretical Monte Carlo CLT density
f_mc_clt = normal_pdf(z_grid, 0, sigma_MC);

% Evaluate independent sampling benchmark density
f_iid = normal_pdf(z_grid, 0, sd_post);

% Plot empirical density of scaled Monte Carlo errors in red
plot(z_grid, f_kde, ...
    'Color', [1.000 0.000 0.000], ...
    'DisplayName', 'Empirical KDE of \surdR(\beta_{MCMC} - \beta_{post})');

% Plot theoretical Monte Carlo CLT density in blue
plot(z_grid,f_mc_clt, ...
    'Color', [0.000 0.000 1.000], ...
    'DisplayName', sprintf('MCMC CLT: N(0, %.2f^2)', sigma_MC));

% Plot independent sampling benchmark density in black
plot(z_grid, f_iid, ...
    'Color', [0.000 0.000 0.000], ...
    'DisplayName', sprintf('i.i.d. benchmark: N(0, %.2f^2)', sd_post));

% Mark zero scaled error with a black dotted vertical line
xline(0, ...
    'LineStyle', ':', ...
    'Color', [0.000 0.000 0.000], ...
    'HandleVisibility', 'off');

% Set horizontal axis limits
xlim([-4 * sigma_MC 4 * sigma_MC]);

% Label horizontal axis
xlabel('Scaled Monte Carlo error \surdR(\beta_{MCMC} - \beta_{post})');

% Label vertical axis
ylabel('Density');

% Display legend
legend('show');

% Release current axes
hold off

% Add figure title
title('Fig. 7. Monte Carlo Central Limit Theorem (R = 5000)', ...
    'FontSize', 11, 'FontWeight', 'bold');
