function result = MwGRunChain(chain_id,n_iter,n_burn,model)
%MwGRunChain Initialize and sample one MCMC chain.
%   MwGSampleTwo supplies the model inputs and calls this function
%   once per chain. The function sets the seed and starting values,
%   then calls MwGEvalInitialLikelihood and MwGStep.

%% 1. Set the chain seed and validate the inputs

% 1.1. Require a valid index into the four sets of starting values.
assert(isscalar(chain_id) && ismember(chain_id,1:4), ...
    'chain_id must be 1, 2, 3, or 4.');

% 1.2. Require the model structure prepared by MwGSetupOne.
assert(nargin >= 4, 'Run MwGSetupOne.m and pass its model as the fourth argument.');

% 1.3. Set a fixed, distinct random-number seed for reproducibility.
rng(20261126 + chain_id,'twister');

%% 2. Load the model and set chain-specific starting values

% 2.1. Get the shared model inputs and copy the baseline chain position.
data = model.data;
K = model.K;
max_hours = model.max_hours;
theta = model.theta;
e = model.e;

% 2.2. Save the baseline parameter vector.
theta_baseline = theta;

% 2.3. Choose dispersed offsets across the four chains for convergence checks.
%      The offsets are specific to this implementation of the Train sampler.
start_factor = [-1.5, -0.5, 0.5, 1.5];
f = start_factor(chain_id); % Use this chain's offset.

% 2.4. Offset the leisure coefficients, age effect, and random-effect scale.
theta(1:K) = theta_baseline(1:K) + ...
    f * [0.15; 0.05 * ones(K-1,1)];
theta(K+1) = theta_baseline(K+1) + f * 0.006;
theta(K+2) = theta_baseline(K+2) + f * 0.05;

% 2.5. Use a positive transformation to keep T above maximum working hours.
theta(K+3) = max_hours + ...
    exp(log(theta_baseline(K+3)-max_hours) + f * 0.15);
theta(K+4) = theta_baseline(K+4) + f * 0.06;
theta(K+5) = theta_baseline(K+5) + f * 0.02;

% 2.6. Use a positive transformation for the discount factor rho.
theta(K+6) = exp(log(theta_baseline(K+6)) + f * 0.012);

% 2.7. Verify the domains of sigma_l, T, and rho.
assert(theta(K+2) > 0 && theta(K+3) > max_hours && ...
       theta(K+6) > 0, 'Invalid chain-specific starting values.');

% 2.8. Save the starting values before sampling.
start_theta = theta;

%% 3. Evaluate the initial likelihood

% 3.1. Compute the starting utilities and likelihood with zero individual effects.
state = MwGEvalInitialLikelihood(model,theta,e);

%% 4. Check the initial likelihood and utilities

% 4.1. Evaluate the independent conditional-likelihood function before estimating.
[log_L_check, U_check] = MwGEvalConditionalLikelihood(theta,e,data,...
    state.survival_prob);

% 4.2. Compute maximum differences in log-likelihoods and lifetime utilities.
max_diff_LL = max(abs(state.log_L_i - log_L_check));
max_diff_U = max(abs(state.U(:) - U_check(:)));

% 4.3. Require finite likelihood and utility values.
assert(all(isfinite(log_L_check)) && all(isfinite(U_check(:))), ...
    'Nonfinite starting likelihood or utility.');

% 4.4. Require agreement with the separate likelihood routine.
assert(max_diff_LL < 1e-8 && max_diff_U < 1e-8, ...
    'Initial and conditional likelihood calculations disagree.');

%% 5. Sample the chain

% 5.1. Display progress for the current chain.
fprintf('Running chain %d of 4 (seed %d).\n',chain_id,20261126+chain_id);

% 5.2. Set iteration counts and run the Metropolis-within-Gibbs sampler.
n_iteration = n_iter; % Total transitions for this chain.
burn_in = n_burn; % Initial transitions excluded from inference.
sampling = MwGStep(model,state,n_iteration,burn_in);

%% 6. Check the final likelihood and utilities

% 6.1. Re-evaluate the conditional likelihood and utilities at the final state.
[log_L_check, U_check] = MwGEvalConditionalLikelihood(sampling.theta,sampling.e,data,...
    state.survival_prob);

% 6.2. Verify the final cached individual log-likelihoods.
assert(max(abs(sampling.log_L_i - log_L_check)) < 1e-8, ...
    'Final individual log-likelihoods are inconsistent.');

% 6.3. Verify the final cached lifetime utilities.
assert(max(abs(sampling.U(:) - U_check(:))) < 1e-8, ...
    'Final cached utilities are inconsistent.');

%% 7. Return the chain results

% 7.1. Package chain identifiers, draws, iteration settings, and acceptance rates.
result.chain_id = chain_id;
result.start_theta = start_theta;
result.theta_draws = sampling.theta_draws;
result.retained_draws = sampling.theta_draws(burn_in+1:end,:);
result.burn_in = burn_in;
result.n_iteration = n_iteration;

% 7.2. Record retained acceptance for effects, gamma, time, and discounting.
result.acceptance_rates = [mean(sampling.acceptance_e(burn_in+1:end)); ...
    mean(sampling.acceptance_gamma(burn_in+1:end)); ...
    mean(sampling.acceptance_T(burn_in+1:end)); ...
    mean(sampling.acceptance_rho(burn_in+1:end))];

end
