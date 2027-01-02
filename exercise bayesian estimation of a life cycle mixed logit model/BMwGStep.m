function sampling = BMwGStep(model,state,n_iteration,burn_in)
%BMwGStep Draw from one four-block Metropolis-within-Gibbs chain.
%   BMwGRunChain supplies the starting position and checked
%   likelihood. This function returns the final position, likelihood,
%   population draws, and acceptance records.

%% 1. Read the model inputs and initial chain state

% 1.1. Read the fixed model inputs used by the sampler.
data = model.data;
X_i = model.X_i;
N = model.N;
K = model.K;
age = model.age;
choice = model.choice;
Q = model.Q;
J = model.J;
max_hours = model.max_hours;

% 1.2. Read the starting position and cached likelihood inputs.
theta = state.theta;
e = state.e;
log_L_i = state.log_L_i;
U = state.U;
alpha_l = state.alpha_l;
survival_prob = state.survival_prob;
ages = state.ages;
alternatives = state.alternatives;

%% 2. Validate the run settings
% Following Train (2009), the MCMC algorithm repeatedly draws from the
% conditional posterior distributions of the model parameters.

% 2.1. Require a positive retained sample and nonnegative burn-in.
assert(n_iteration > burn_in && burn_in >= 0, ...
    'Invalid number of iterations or burn-in.');

%% 3. Allocate draws and acceptance records

% 3.1. Store the population-level parameter vector at each iteration
%      (n_iteration x (K+6)).
theta_draws = zeros(n_iteration,length(theta));

% 3.2. Store the total conditional log-likelihood at each iteration.
log_L_draws = zeros(n_iteration,1);

% 3.3. Store acceptance decisions for the Metropolis-Hastings updates.
% Acceptance indicator for individual random effects.
acceptance_e = zeros(n_iteration,1);

% Acceptance indicator for utility-function parameters.
acceptance_gamma = zeros(n_iteration,1);

% Track the four separate population-coefficient acceptance decisions.
acceptance_gamma_blocks = zeros(n_iteration,4);

% Acceptance indicator for total available time.
acceptance_T = zeros(n_iteration,1);

% Acceptance indicator for the discount factor.
acceptance_rho = zeros(n_iteration,1);

%% 4. Define the prior and four-block proposal
% This is a proposal-tuning change, not a change to the likelihood, model,
% prior distribution or posterior target. The block composition is not
% prescribed by Train (2009).

% 4.1. Verify dimension and partition gamma = [beta_l(1:10); eta_l; alpha_y; alpha_ly].
assert(K == 10, 'The four groups below assume K = 10.');
gamma_idx = [1:K, K+1, K+4, K+5];
gamma_blocks = {...
    [1, K+1, K+2, K+3], ... % beta_l_1, eta_l, alpha_y, alpha_ly
    2:4, ...                % beta_l_2 to beta_l_4
    5:7, ...                % beta_l_5 to beta_l_7
    8:K };                  % beta_l_8 to beta_l_10
n_gamma_blocks = numel(gamma_blocks);
assert(isequal(sort([gamma_blocks{:}]),1:(K+3)), ...
    'Every population coefficient must appear in exactly one block.');

% 4.2. Set independent normal prior mean and standard deviations for gamma.
m_0 = zeros(K+3,1);
prior_sd = [10; 3*ones(K-1,1); 0.2; 3; 1];

% 4.3. Configure block-specific proposal scales and correlated first-block factor
%      linking beta_l_1 and eta_l around age 80.
proposal_sd_gamma = 0.3 * ...
    [0.02; 0.01*ones(K-1,1); 0.001; 0.005; 0.005];
proposal_sd_gamma(1) = 0.024;
proposal_sd_gamma([gamma_blocks{2:3}]) = 3 * ...
    proposal_sd_gamma([gamma_blocks{2:3}]);
reference_age = 80;
L_gamma = diag(proposal_sd_gamma);
L_gamma(1,K+1) = -reference_age * proposal_sd_gamma(K+1);

%% 5. Run the MCMC sampling loop
% Each iteration updates the model parameters conditional on the latest
% sampled values of the other parameters, forming a Markov chain targeting
% the joint posterior distribution.

% 5.1. Iterate over MCMC transitions.
for s = 1:n_iteration

    % 5.1.1. Update time, variance, and survival-discount weights.
    T = theta(K+3);
    sigma2_l = theta(K+2)^2;
    rho = theta(K+6);
    discount = rho .^ (age - 60);
    w = discount .* survival_prob;

    % 5.1.2. Precompute how individual effects change lifetime utility:
    %        D(i,q,j) = sum_t w(t) * log(T - hours(i,t,q,j)) (N x Q x J).
    D = zeros(N,Q,J);

    % Loop over retirement-choice situations.
    for q = 1:Q

        % Current retirement-choice situation.
        ages_l = ages(q);

        % Loop over retirement alternatives.
        for j = 1:J

            % Current retirement alternative.
            alternatives_l = alternatives{j};

            % Variable name for the working-hours path.
            hours_name = sprintf('h_i_t_%d%s',ages_l,alternatives_l);

            % Extract the working-hours path.
            hours = data.(hours_name);

            % Calculate weighted log-leisure contribution to lifetime utility.
            D(:,q,j) = sum(log(T - hours) .* w, 2);

        end

    end

    % 5.1.3. Update individual effects with Metropolis-Hastings.
    delta_e = 0.3;
    accepted_e = false(N,1);

    % Update each individual's random effect separately.
    for i = 1:N

        % Generate proposed random effect: e_prop = e(i) + delta_e * z, z ~ N(0,1).
        e_prop = e(i) + delta_e * randn;

        % Calculate the proposed change in the random effect.
        delta = e_prop - e(i);

        % Extract current lifetime utilities for individual i (Q x J).
        U_curr = reshape(U(i,:,:), Q, J);

        % Update lifetime utilities linearly under the proposed effect.
        U_prop = U_curr + delta * reshape(D(i,:,:), Q, J);

        % Calculate proposed conditional logit probabilities via log-sum-exp.
        maxU_prop = max(U_prop, [], 2);
        log_denom_prop = maxU_prop + log(sum(exp(U_prop - maxU_prop), 2));

        % Identify alternatives chosen by individual i across Q situations.
        chosen_idx = sub2ind([Q,J], (1:Q)', choice(i,:)');

        % Calculate proposed individual log-likelihood.
        log_L_prop = sum(U_prop(chosen_idx) - log_denom_prop);

        % Calculate log Metropolis-Hastings acceptance ratio under e_i ~ N(0,sigma2_l).
        log_ratio = log_L_prop - log_L_i(i) ...
            - (e_prop^2 - e(i)^2) / (2*sigma2_l);

        % Accept or reject proposal with probability min(1,exp(log_ratio)).
        if log(rand) < min(0, log_ratio)

            % Update individual effect, cached utilities, leisure preferences, and LL.
            e(i) = e_prop;
            U(i,:,:) = reshape(U_prop, 1, Q, J);
            alpha_l(i,:) = alpha_l(i,:) + delta;
            log_L_i(i) = log_L_prop;
            accepted_e(i) = true;

        end

    end

    % Calculate the acceptance rate of the individual proposals.
    acceptance_rate_e = mean(accepted_e);

    % 5.1.4. Update population coefficients in four sequential blocks.
    gamma = theta(gamma_idx);
    accepted_gamma_blocks = false(1,n_gamma_blocks);

    % Visit the blocks in order and condition on the latest accepted state.
    for block_id = 1:n_gamma_blocks
        % Read the gamma indices in the current block.
        idx = gamma_blocks{block_id};

        % Add a normal random-walk increment to this block only.
        proposed_gamma = gamma;
        proposed_gamma(idx) = gamma(idx) + ...
            L_gamma(idx,idx) * randn(numel(idx),1);

        % Insert the proposed population coefficients into theta.
        proposed_theta = theta;
        proposed_theta(gamma_idx) = proposed_gamma;

        % Evaluate the likelihood and utilities at the proposed coefficients.
        [log_L_proposed,U_proposed] = BMwGEvalConditionalLikelihood( ...
            proposed_theta,e,data,survival_prob);

        % Reject invalid likelihood evaluations without changing the state.
        if ~all(isfinite(log_L_proposed(:))) || ...
           ~all(isfinite(U_proposed(:)))
            continue;
        end

        % Compute the log-prior change and Metropolis-Hastings ratio.
        current_z = (gamma(idx)-m_0(idx))./prior_sd(idx);
        proposed_z = (proposed_gamma(idx)-m_0(idx))./prior_sd(idx);
        log_prior_change = -0.5 * (sum(proposed_z.^2)-sum(current_z.^2));
        log_ratio_gamma = sum(log_L_proposed)-sum(log_L_i) ...
            + log_prior_change;

        % Accept the block with its Metropolis-Hastings probability.
        if log(rand) < min(0,log_ratio_gamma)
            gamma = proposed_gamma;
            theta = proposed_theta;
            log_L_i = log_L_proposed;
            U = U_proposed;

            beta_l = theta(1:K);
            eta_l = theta(K+1);
            alpha_y = theta(K+4);
            alpha_ly = theta(K+5);
            X_ibeta_l = X_i*beta_l;
            age_effect = eta_l*age;
            alpha_l = X_ibeta_l + age_effect + e;

            accepted_gamma_blocks(block_id) = true;
        end
    end

    % Record overall block acceptance fraction and per-block decisions.
    accepted_gamma = mean(accepted_gamma_blocks);
    acceptance_gamma_blocks(s,:) = accepted_gamma_blocks;

    % 5.1.5. Update the time endowment with Metropolis-Hastings.
    % Transform T = max_hours + exp(tau) so T > max_hours strictly holds.
    T = theta(K+3);
    if T <= max_hours
        error('Current T must be greater than max_hours');
    end

    tau = log(T - max_hours);
    m_tau = log(10);
    sd_tau = 1.5;
    log_prior_tau = -0.5 * ((tau - m_tau) / sd_tau)^2;

    % Propose on the unconstrained tau scale and transform back.
    proposal_sd_tau = 0.03;
    tau_proposed = tau + proposal_sd_tau * randn;
    T_proposed = max_hours + exp(tau_proposed);

    theta_T_proposed = theta;
    theta_T_proposed(K+3) = T_proposed;

    % Recalculate conditional log-likelihood under proposed T.
    [logL_T_proposed,U_T_proposed] = BMwGEvalConditionalLikelihood( ...
        theta_T_proposed,e,data,survival_prob);

    LL_current = sum(log_L_i);
    LL_T_proposed = sum(logL_T_proposed);
    log_prior_tau_proposed = -0.5 * ...
        ((tau_proposed - m_tau) / sd_tau)^2;
    log_ratio_tau = LL_T_proposed - LL_current ...
        + log_prior_tau_proposed - log_prior_tau;

    % Accept or reject proposed time endowment.
    accepted_T = false;
    if log(rand) < min(0, log_ratio_tau)

        tau = tau_proposed;
        T = T_proposed;
        theta = theta_T_proposed;
        log_L_i = logL_T_proposed;
        U = U_T_proposed;
        log_prior_tau = log_prior_tau_proposed;
        accepted_T = true;

    end

    % 5.1.6. Update the random-effect variance with Gibbs sampling.
    % Conjugate inverse-gamma update: sigma2_l | e ~ IG(a_0 + N/2, b_0 + 0.5*sum(e.^2)).
    a_0 = 2;
    b_0 = 0.1;
    post_a = a_0 + N / 2;
    post_b = b_0 + 0.5 * sum(e.^2);

    sigma2_l = post_b / randg(post_a);
    sigma_l = sqrt(sigma2_l);
    theta(K+2) = sigma_l;

    % 5.1.7. Update the discount factor with Metropolis-Hastings.
    % Transform rho = exp(kappa) so rho > 0 strictly holds.
    rho = theta(K+6);
    kappa = log(rho);
    m_kappa = 0;
    sd_kappa = 0.1;
    log_prior_kappa = -0.5 * ((kappa - m_kappa) / sd_kappa)^2;

    % Propose on the unconstrained kappa scale and transform back.
    proposal_sd_kappa = 0.0025;
    kappa_proposed = kappa + proposal_sd_kappa * randn;
    rho_proposed = exp(kappa_proposed);

    theta_rho_proposed = theta;
    theta_rho_proposed(K+6) = rho_proposed;

    % Recalculate conditional log-likelihood under proposed rho.
    [logL_rho_proposed, U_rho_proposed] = BMwGEvalConditionalLikelihood( ...
        theta_rho_proposed, e, data, survival_prob);

    LL_current = sum(log_L_i);
    LL_rho_proposed = sum(logL_rho_proposed);
    log_prior_kappa_proposed = -0.5 * ((kappa_proposed - m_kappa) ...
        / sd_kappa)^2;
    log_ratio_kappa = LL_rho_proposed - LL_current ...
        + log_prior_kappa_proposed - log_prior_kappa;

    % Accept or reject proposed discount factor.
    accepted_rho = false;
    if log(rand) < min(0, log_ratio_kappa)

        kappa = kappa_proposed;
        rho = rho_proposed;
        theta = theta_rho_proposed;
        log_L_i = logL_rho_proposed;
        U = U_rho_proposed;
        log_prior_kappa = log_prior_kappa_proposed;

        discount = rho .^ (age - 60);
        w = discount .* survival_prob;
        accepted_rho = true;

    end

    % 5.1.8. Store draws and acceptance decisions.
    theta_draws(s,:) = theta(:)';
    log_L_draws(s) = sum(log_L_i);
    acceptance_e(s) = acceptance_rate_e;
    acceptance_gamma(s) = accepted_gamma;
    acceptance_T(s) = accepted_T;
    acceptance_rho(s) = accepted_rho;

end

%% 6. Return the final state and sampling results

% 6.1. Package final chain state, parameter draws, and acceptance histories.
sampling = struct('theta',theta,'e',e,'log_L_i',log_L_i,'U',U, ...
    'theta_draws',theta_draws,'log_L_draws',log_L_draws, ...
    'acceptance_e',acceptance_e,'acceptance_gamma',acceptance_gamma, ...
    'acceptance_T',acceptance_T,'acceptance_rho',acceptance_rho);

sampling.acceptance_gamma_blocks = acceptance_gamma_blocks;

end
