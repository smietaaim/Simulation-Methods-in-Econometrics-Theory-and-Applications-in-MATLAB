function state = MwGEvalInitialLikelihood(model,theta,e)
%MwGEvalInitialLikelihood Evaluate utility and likelihood at the starting values.
%   MwGRunChain calls this function once for each chain and
%   checks the results against MwGEvalConditionalLikelihood.

%% 1. Read the model inputs and starting parameters

% 1.1. Extract model data and dimensions.
X_i = model.X_i;
N = model.N;
K = model.K;
age = model.age;
choice = model.choice;
Q = model.Q;
J = model.J;
data = model.data;

% 1.2. Extract population-level parameters from theta.
beta_l   = theta(1:K);
eta_l    = theta(K+1);
sigma_l  = theta(K+2);
sigma2_l = sigma_l^2;
T        = theta(K+3);
alpha_y  = theta(K+4);
alpha_ly = theta(K+5);
rho      = theta(K+6);

%% 2. Calculate individual leisure preferences
% Following the retirement-choice model of Kantarcı et al. (2025), leisure
% preferences depend on observed characteristics, age, and unobserved
% individual heterogeneity:
%
%     alpha_l(i,t) = X_i(i,:) * beta_l + eta_l * age(t) + e(i).

% 2.1. Contribution of observed individual characteristics (N x 1).
X_ibeta_l = X_i * beta_l;

% 2.2. Contribution of age (1 x 41).
age_effect = eta_l * age;

% 2.3. Contribution of unobserved individual heterogeneity (N x 1).
random_effect = e;

% 2.4. Combine all components to obtain an N x 41 matrix of leisure
%      preferences, where element (i,t) corresponds to the leisure preference
%      of individual i at age t.
alpha_l = X_ibeta_l + age_effect + random_effect;

%% 3. Combine discount and survival weights
% Lifetime utility is obtained by summing period utilities over ages
% 60,...,100 using discount and survival weights:
%
%     w(t) = rho^(age(t)-60) * survival_prob(t).

% 3.1. Discount-factor component: discount(t) = rho^(age(t)-60).
discount = rho .^ (age-60);

% 3.2. Probability of surviving to age t, conditional on being alive at age 60.
survival_prob = [1.0000 0.9943 0.9878 0.9809 0.9733 0.9650 0.9564 ...
    0.9468 0.9367 0.9258 0.9138 0.9008 0.8865 0.8705 ...
    0.8536 0.8352 0.8152 0.7933 0.7698 0.7449 0.7173 ...
    0.6864 0.6529 0.6173 0.5791 0.5385 0.4943 0.4491 ...
    0.4027 0.3545 0.3076 0.2612 0.2188 0.1779 0.1406 ...
    0.1071 0.0808 0.0586 0.0405 0.0277 0.0186];

% 3.3. Combined discount and survival weights (1 x 41).
w = discount .* survival_prob;

%% 4. Define the retirement ages and choice alternatives

% 4.1. Define the three retirement-choice situations corresponding to
%      retirement ages 61, 63, and 65.
ages = [61,63,65];

% 4.2. Define the retirement-choice alternatives.
alternatives = {'E','P','L'};

%% 5. Calculate lifetime utility for each alternative

% 5.1. Initialize U(i,q,j) for the lifetime utility of individual i
%      associated with alternative j in choice situation q.
U = zeros(N,Q,J);

% 5.2. Loop over choice situations and alternatives to compute lifetime utilities.
for q = 1:Q

    ages_l = ages(q);

    % Loop over alternatives.
    for j = 1:J

        alternatives_l = alternatives{j};

        % Variable name for the working-hours path.
        hours_name = sprintf('h_i_t_%d%s', ages_l, alternatives_l);
        % Variable name for the income path.
        income_name = sprintf('y_i_t_%d%s', ages_l, alternatives_l);
        % Working-hours path (N x 41).
        hours = data.(hours_name);
        % Income path (N x 41).
        income = data.(income_name);

        % Leisure equals total available time minus working hours.
        leisure = T - hours;
        % Log leisure.
        log_leisure = log(leisure);
        % Log income.
        log_income = log(income);

        % Period utility for all individuals and ages.
        u = alpha_l .* log_leisure ...
            + alpha_y * log_income ...
            + alpha_ly * (log_leisure .* log_income);

        % Apply discount and survival weights and sum over ages.
        U(:,q,j) = sum(u .* w, 2);

    end

end

%% 6. Calculate conditional log-choice probabilities
% Following Train (2009), conditional on the individual-specific random
% effects, the choice probabilities take the standard multinomial logit
% form:
%
%     P(i,q,j) = exp(U(i,q,j)) / sum_k exp(U(i,q,k)),
%
% where U has dimensions N x Q x J.

% 6.1. Subtract the maximum utility to prevent numerical overflow without
%      changing the logit probabilities.
maxU = max(U,[],3);

% 6.2. Compute exponentiated utilities.
expU = exp(U-maxU);

% 6.3. Calculate the log of the denominator using the log-sum-exp formulation.
log_denom = maxU + log(sum(expU,3));

% 6.4. Compute conditional log-choice probabilities for all individuals,
%      choice situations, and alternatives.
log_P = U - log_denom;

%% 7. Select the log-probabilities of the observed choices
% Following Train (2009), the conditional likelihood for an individual is
% the product of the probabilities of their observed choices across all
% choice situations:
%
%     L_i(i) = prod_q P(i,q,choice(i,q)).
%
% Taking logs transforms this product into a sum:
%
%     log_L_i(i) = sum_q log(P(i,q,choice(i,q))).
%
% Conditional on the individual-specific random effect, the choice errors
% are independent across situations.

% 7.1. Initialize the N x Q matrix of observed log-probabilities.
log_P_chosen = zeros(N,Q);

% 7.2. Select the log-probability of the observed alternative for each
%      individual and choice situation.
for i = 1:N
    % Loop over choice situations.
    for q = 1:Q
        j = choice(i,q);
        log_P_chosen(i,q) = log_P(i,q,j);
    end

end

%% 8. Sum the log-probabilities for each individual

% 8.1. Sum observed log-probabilities across choice situations to obtain
%      one conditional log-likelihood contribution per individual (N x 1).
log_L_i = sum(log_P_chosen,2);

%% 9. Return the initial state of the chain

% 9.1. Keep the chain position and its cached likelihood and utility inputs.
state = struct('theta',theta,'e',e,'log_L_i',log_L_i,'U',U, ...
    'alpha_l',alpha_l,'survival_prob',survival_prob,'ages',ages, ...
    'alternatives',{alternatives});

end
