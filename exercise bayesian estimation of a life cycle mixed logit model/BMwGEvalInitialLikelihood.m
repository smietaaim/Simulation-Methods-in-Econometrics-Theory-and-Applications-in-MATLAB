function state = BMwGEvalInitialLikelihood(model,theta,e)
%BMwGEvalInitialLikelihood Evaluate the initial state and likelihoods.
%   STATE = BMwGEvalInitialLikelihood(MODEL,THETA,E) computes the
%   initial utilities, survival weights, and conditional log-likelihoods
%   used by BMwGRunChain.

%% 1. Extract data and dimensions

% 1.1. Read model data, dimensions, and maximum observed working hours.
data = model.data;
X_i = model.X_i;
N = model.N;
K = model.K;
age = model.age;
choice = model.choice;
Q = model.Q;
J = model.J;
max_hours = model.max_hours;

% 1.2. Define the retirement-choice situations and alternatives.
ages = [61,63,65];
alternatives = {'E','P','L'};

%% 2. Extract parameters

% 2.1. Extract population-level parameters from theta.
beta_l   = theta(1:K);
eta_l    = theta(K+1);
T        = theta(K+3);
alpha_y  = theta(K+4);
alpha_ly = theta(K+5);
rho      = theta(K+6);

% 2.2. Confirm that total available time exceeds maximum working hours.
assert(T > max_hours, ...
    'Initial T must exceed maximum observed working hours.');

%% 3. Construct individual and age-specific leisure preferences

% 3.1. Contribution of observed individual characteristics (N x 1).
X_ibeta_l  = X_i * beta_l;

% 3.2. Contribution of age (1 x 41).
age_effect = eta_l * age;

% 3.3. Combine observed characteristics, age, and random effects (N x 41).
alpha_l    = X_ibeta_l + age_effect + e;

%% 4. Compute survival probabilities and lifetime utility weights

% 4.1. Survival probabilities from age 60 to 100 (Kantarcı et al., 2025).
survival_prob = [ ...
    1.0000, 0.9943, 0.9878, 0.9806, 0.9725, 0.9636, 0.9537, 0.9428, 0.9309, 0.9178, ...
    0.9035, 0.8880, 0.8712, 0.8530, 0.8333, 0.8122, 0.7896, 0.7654, 0.7397, 0.7124, ...
    0.6837, 0.6535, 0.6220, 0.5892, 0.5553, 0.5205, 0.4849, 0.4488, 0.4125, 0.3762, ...
    0.3402, 0.3049, 0.2705, 0.2374, 0.2058, 0.1761, 0.1485, 0.1232, 0.1003, 0.0800, ...
    0.0186];

% 4.2. Verify that survival_prob matches the length of the age grid.
assert(length(survival_prob) == length(age), ...
    'survival_prob must have the same length as age.');

% 4.3. Compute discount factors and combined lifetime utility weights (1 x 41).
discount = rho .^ (age - 60);
w = discount .* survival_prob;

%% 5. Compute initial conditional log-likelihood and lifetime utilities

% 5.1. Evaluate conditional log-likelihoods and lifetime utilities.
[log_L_i,U] = BMwGEvalConditionalLikelihood(theta,e,data,survival_prob);

% 5.2. Verify utility dimensions and finiteness of log-likelihoods.
assert(isequal(size(U),[N,Q,J]), ...
    'Unexpected dimensions for initial utility array U.');
assert(all(isfinite(log_L_i)), ...
    'Initial conditional log-likelihood must be finite.');

%% 6. Return initialized state

% 6.1. Bundle the chain position, cached likelihoods, utilities, and weights.
state = struct( ...
    'theta',theta,'e',e,'log_L_i',log_L_i,'U',U, ...
    'alpha_l',alpha_l,'survival_prob',survival_prob, ...
    'w',w,'ages',ages,'alternatives',{alternatives});

end
