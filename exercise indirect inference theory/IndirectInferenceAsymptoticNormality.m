% Exercise - Asymptotic normality of the indirect inference estimator

%% 1. Aim of the exercise

% The aim of this exercise is to illustrate the convergence rate and
% asymptotic normality of the indirect inference estimator as the sample
% size T increases, using an MA(1) structural model,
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

%% 3. Load simulation results

% Check whether the saved simulation results are available
if isfile('Results.mat')

    % Load the Monte Carlo results from the preceding exercise
    fprintf('Loading saved Monte Carlo results from Results.mat...\n');
    load('Results.mat');

    % Determine the number of sample-size scenarios
    N_T = length(T_grid);

else

    % Display an error message if the results file is missing
    fprintf('First run IndirectInferenceConsistency.m\n');
    return;

end

%% 4. Compute scaled statistics and theoretical asymptotic variances

% 4.1. Construct the square-root sample-size matrix
sqrt_T_mat = sqrt(repmat(T_grid,N_sim,1));

% 4.2. Compute the scaled auxiliary estimation errors
scaled_beta_err = sqrt_T_mat .* (beta_hat_mc - b_theta0);

% 4.3. Compute the scaled indirect inference estimation errors
Z_T = sqrt_T_mat .* (theta_ii_mc - theta_0);

% 4.4. Compute the theoretical asymptotic variance of the auxiliary estimator
V_beta = 1 - 3 * (b_theta0^2) + 4 * (b_theta0^4);

% 4.5. Compute the theoretical asymptotic standard deviation
sigma_beta = sqrt(V_beta);

% 4.6. Compute the derivative of the binding function at theta_0
b_prime_0 = (1 - theta_0^2) / ((1 + theta_0^2)^2);

% 4.7. Compute the theoretical asymptotic standard deviation of the II estimator
sigma_II = sqrt((1 + 1/R) * V_beta / (b_prime_0^2));

%% 5. Plot convergence of the scaled auxiliary estimator

% 5.1. Compute the Monte Carlo mean of the scaled auxiliary errors
mean_sb = mean(scaled_beta_err,1);

% 5.2. Compute the standard deviation of the scaled auxiliary errors
std_sb = std(scaled_beta_err,0,1);

% 5.3. Create the figure
figure('Position',[100 100 1000 1000]);
% Retain existing plots when adding new curves
hold on
% Plot the empirical mean plus or minus one standard deviation
fill([T_grid,fliplr(T_grid)], ...
    [mean_sb + std_sb,fliplr(mean_sb - std_sb)], ...
    [1.000 0.000 0.000], ...
    'FaceAlpha',0.25, ...
    'EdgeColor','none', ...
    'DisplayName','Empirical \pm 1 std. dev.');
% Plot the Monte Carlo mean of the scaled auxiliary errors
plot(T_grid,mean_sb, ...
    'Color',[0.000 0.000 0.000], ...
    'DisplayName','Sample mean');
% Plot the positive theoretical asymptotic standard deviation
yline(sigma_beta,':', ...
    'Color',[1.000 0.000 0.000], ...
    'DisplayName', ...
    sprintf('Theoretical \\pm\\sigma_\\beta = \\pm%.2f',sigma_beta));
% Plot the negative theoretical asymptotic standard deviation
yline(-sigma_beta,':', ...
    'Color',[1.000 0.000 0.000], ...
    'DisplayName', ...
    sprintf('Negative theoretical \\sigma_\\beta = -%.2f',sigma_beta));
% Plot the horizontal reference line at zero
yline(0,':', ...
    'Color',[0.500 0.500 0.500], ...
    'DisplayName','Zero estimation error');
% Set logarithmic scale and major ticks
set(gca,'XScale','log', ...
        'XMinorTick','off', ...
        'XTick',T_grid);
% Set the x-axis limits
xlim([min(T_grid) max(T_grid)]);
% Set the y-axis limits
ylim([-2 2]);
% Add title
title(['Fig. 1. Auxiliary rate: ' ...
    '\surd{T}(\beta_T - b(\theta_0)) = O_p(1)']);
% Add x-axis label
xlabel('Sample size (T)');
% Add y-axis label
ylabel('Scaled auxiliary error \surd{T}(\beta_T - b(\theta_0))');
% Display the legend
legend('show');
% Release the current figure
hold off

%% 6. Plot convergence of the scaled indirect inference estimator

% 6.1. Compute the Monte Carlo mean of the scaled II errors
mean_zt = mean(Z_T,1);

% 6.2. Compute the standard deviation of the scaled II errors
std_zt = std(Z_T,0,1);

% 6.3. Create the figure
figure('Position',[100 100 1000 1000]);
% Retain existing plots when adding new curves
hold on
% Plot the empirical mean plus or minus one standard deviation
fill([T_grid,fliplr(T_grid)], ...
    [mean_zt + std_zt,fliplr(mean_zt - std_zt)], ...
    [0.301 0.745 0.933], ...
    'FaceAlpha',0.25, ...
    'EdgeColor','none', ...
    'DisplayName','Empirical \pm 1 std. dev.');
% Plot the Monte Carlo mean of the scaled II errors
plot(T_grid,mean_zt, ...
    'Color',[0.000 0.000 0.000], ...
    'DisplayName','Sample mean of Z_T');
% Plot the positive theoretical asymptotic standard deviation
yline(sigma_II,':', ...
    'Color',[1.000 0.000 0.000], ...
    'DisplayName', ...
    sprintf('Theoretical \\pm\\sigma_{II} = \\pm%.2f',sigma_II));
% Plot the negative theoretical asymptotic standard deviation
yline(-sigma_II,':', ...
    'Color',[1.000 0.000 0.000], ...
    'DisplayName', ...
    sprintf('Negative theoretical \\sigma_{II} = -%.2f',sigma_II));
% Plot the horizontal reference line at zero
yline(0,':', ...
    'Color',[0.500 0.500 0.500], ...
    'DisplayName','Zero estimation error');
% Set logarithmic scale and major ticks
set(gca,'XScale','log', ...
        'XMinorTick','off', ...
        'XTick',T_grid);
% Set the x-axis limits
xlim([min(T_grid) max(T_grid)]);
% Set the y-axis limits
ylim([-4 4]);
% Add title
title(['Fig. 2. Structural rate: ' ...
    'Z_T = \surd{T}(\theta_{II} - \theta_0) = O_p(1)']);
% Add x-axis label
xlabel('Sample size (T)');
% Add y-axis label
ylabel('Scaled II statistic Z_T = \surd{T}(\theta_{II} - \theta_0)');
% Display the legend
legend('show');
% Release the current figure
hold off

%% 7. Plot asymptotic normality of the indirect inference estimator

% 7.1. Define the sample sizes used for the density comparisons
T_selected = [50,250,5000];

% 7.2. Define the evaluation grid for the scaled statistic
z_grid = linspace(-6,6,300);

% 7.3. Compute the theoretical asymptotic normal density
norm_pdf = (1 / (sqrt(2 * pi) * sigma_II)) * ...
    exp(-0.5 * (z_grid / sigma_II).^2);

% 7.4. Create the figure
figure('Position',[100 100 1200 450]);
% Add the overall figure title
sgtitle(['Fig. 3. Asymptotic normality of scaled statistic ' ...
    'Z_T = \surd{T}(\theta_{II} - \theta_0)'], ...
    'FontSize',11, ...
    'FontWeight','bold');
% Loop over selected sample sizes
for p = 1:length(T_selected)

    % Identify the position of the selected sample size
    k = find(T_grid == T_selected(p),1);
    
    % Compute the empirical kernel density of the scaled II statistic
    [kde_pdf,~] = ksdensity(Z_T(:,k),z_grid);
    
    % Select the current subplot
    subplot(1,3,p);
    
    % Retain existing plots when adding new curves
    hold on
    
    % Plot the empirical kernel density
    plot(z_grid,kde_pdf, ...
        'Color',[0.000 0.000 0.000], ...
        'DisplayName','Empirical KDE of Z_T');
    
    % Plot the theoretical asymptotic normal density
    plot(z_grid,norm_pdf, ...
        'Color',[1.000 0.000 0.000], ...
        'DisplayName',sprintf('N(0, %.2f^2)',sigma_II));
    
    % Plot the vertical reference line at zero
    xline(0,':', ...
        'Color',[0.500 0.500 0.500]);
    
    % Set the x-axis limits
    xlim([-6 6]);
    
    % Set the y-axis limits
    ylim([0 0.32]);
    
    % Add subplot title
    title(sprintf('T = %d',T_grid(k)));
    
    % Add x-axis label
    xlabel('Scaled statistic Z_T');
    
    % Add y-axis label
    ylabel('Density');
    
    % Display the legend in the final subplot
    if p == 3
        legend('show');
    end
    
    % Release the current subplot
    hold off

end
