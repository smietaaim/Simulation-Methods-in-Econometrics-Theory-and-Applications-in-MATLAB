function [log_L_i,U] = MwGEvalConditionalLikelihood(theta,e,data,survival_prob)
%MwGEvalulConditionalLikelihood Calculate individual conditional log-likelihoods.
%   [LOG_L_I,U] = MwGEvalulConditionalLikelihood(THETA,E,DATA,SURVIVAL_PROB)
%   computes individual conditional log-likelihoods and systematic
%   lifetime utilities for the retirement-choice model of Kantarcı et al. (2025).
%
%   Following the mixed logit framework of Train (2009), conditional on the
%   individual-specific random effects e, choice probabilities take the
%   multinomial logit form.
%
%   Inputs:
%     theta         - (K+6) x 1 vector of population-level parameters.
%     e             - N x 1 vector of individual-specific leisure effects.
%     data          - Structure containing observed characteristics,
%                     retirement choices, working-hours paths, income
%                     paths, and ages.
%     survival_prob - 1 x 41 vector of survival probabilities.
%
%   Outputs:
%     log_L_i       - N x 1 vector of individual conditional log-likelihood
%                     contributions.
%     U             - N x Q x J array of systematic lifetime utilities.

%% 1. Extract data dimensions and model parameters

% 1.1. Observed individual characteristics (N x K).
X_i = data.X_i;

% 1.2. Age vector: 1 x 41 vector containing ages 60,...,100.
age = data.t(:)';

% 1.3. Number of individuals.
N = size(X_i,1);

% 1.4. Number of observed characteristics.
K = size(X_i,2);

% 1.5. Extract the parameters that directly enter lifetime utilities.
%      The random-effect standard deviation theta(K+2) is not needed here
%      because this function conditions on the supplied individual effects e.
% Leisure-preference coefficients.
beta_l = theta(1:K);

% Age effect in leisure preferences.
eta_l = theta(K+1);

% Total available time.
T = theta(K+3);

% Income-utility coefficient.
alpha_y = theta(K+4);

% Leisure-income interaction coefficient.
alpha_ly = theta(K+5);

% Discount factor.
rho = theta(K+6);

%% 2. Calculate leisure preferences and lifetime weights

% 2.1. Individual leisure preference at every age (N x 41):
%      alpha_l(i,t) = X_i(i,:) * beta_l + eta_l * age(t) + e(i).
%      The same e(i) applies to all of individual i's choice situations.
alpha_l = X_i * beta_l + eta_l * age + e;

% 2.2. Apply the discount and survival probabilities (1 x 41).
w = rho .^ (age - 60) .* survival_prob;

%% 3. Calculate systematic lifetime utilities

% 3.1. Define the three retirement-choice situations (ages 61, 63, and 65).
ages = [61,63,65];

% 3.2. Define the retirement-choice alternatives:
%      E = early retirement, P = partial retirement, L = late retirement.
alternatives = {'E','P','L'};

% 3.3. Number of retirement-choice situations.
Q = length(ages);

% 3.4. Number of retirement alternatives.
J = length(alternatives);

% 3.5. Initialize U(i,q,j) for the lifetime utility of individual i,
%      situation q, and alternative j (N x Q x J).
U = zeros(N,Q,J);

% 3.6. Loop over choice situations and alternatives to compute lifetime utilities.
for q = 1:Q

    % Current retirement-choice situation.
    ages_loop = ages(q);

    % Loop over retirement alternatives within each situation.
    for j = 1:J

        % Current retirement alternative.
        alternatives_loop = alternatives{j};

        % Extract the corresponding hours and income paths (N x 41).
        % Working-hours variable name.
        hours_name = sprintf('h_i_t_%d%s',ages_loop,alternatives_loop);

        % Income variable name.
        income_name = sprintf('y_i_t_%d%s',ages_loop,alternatives_loop);

        % Working-hours path.
        hours_loop = data.(hours_name);

        % Leisure path.
        leisure_loop = T - hours_loop;

        % Income path.
        income_loop = data.(income_name);

        % Calculate log leisure and log income for period utility.
        log_leisure = log(leisure_loop);

        % Log income.
        log_income = log(income_loop);

        % Period utility combines leisure, income, and their interaction (N x 41).
        u = alpha_l .* log_leisure + alpha_y * log_income + ...
            alpha_ly * (log_leisure .* log_income);

        % Sum discounted, survival-weighted utility across all ages (N x 1).
        U(:,q,j) = sum(u .* w, 2);

    end

end

%% 4. Calculate individual conditional log-likelihoods

% 4.1. Assemble observed retirement choices as an N x Q matrix, where column q
%      contains the observed choice for ages 61, 63, and 65
%      (1 = early, 2 = partial, 3 = late retirement).
choice = [data.choice_at_age_regime_61(:),...
          data.choice_at_age_regime_63(:), ...
          data.choice_at_age_regime_65(:)];

% 4.2. Compute the maximum utility across alternatives for numerical stability.
maxU = max(U,[],3);

% 4.3. Compute the log-choice denominator via log-sum-exp:
%      log_denom(i,q) = log(sum_j exp(U(i,q,j))).
log_denom = maxU + log(sum(exp(U - maxU),3));

% 4.4. Initialize the N x 1 vector of individual conditional log-likelihoods.
log_L_i = zeros(N,1);

% 4.5. Sum the log-probability of the observed alternative across choice
%      situations for each individual:
%      log_L_i(i) = sum_q [U(i,q,choice(i,q)) - log_denom(i,q)].
for i = 1:N

    % Loop over observed choice situations.
    for q = 1:Q

        j = choice(i,q);

        log_L_i(i) = log_L_i(i) + ...
            U(i,q,j) - log_denom(i,q);

    end

end

end
