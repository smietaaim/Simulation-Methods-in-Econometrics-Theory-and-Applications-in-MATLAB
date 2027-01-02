function sampling = MwGStep(model,state,n_iteration,~)
%MwGStep Draw from one original Metropolis-within-Gibbs chain.
%   MwGRunChain supplies the starting position and checked
%   likelihood. This function returns the final position, likelihood,
%   population draws, and acceptance records.

%% 1. Read the model inputs and initial chain state

% 1.1. Extract model data and dimensions.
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

%% 2. Review the MCMC settings
% Following Train (2009), the MCMC algorithm repeatedly draws from the
% conditional posterior distributions of the model parameters.
%
% n_iteration denotes the total number of MCMC iterations (supplied by MwGRunChain).
% burn_in denotes the initial iterations discarded before posterior summaries
% (supplied by MwGRunChain).

%% 3. Allocate storage for draws, log-likelihoods, and acceptance rates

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

% Acceptance indicator for total available time.
acceptance_T = zeros(n_iteration,1);

% Acceptance indicator for the discount factor.
acceptance_rho = zeros(n_iteration,1);

%% 4. Run the MCMC sampling loop
% Each iteration updates the model parameters conditional on the latest
% sampled values of the other parameters, forming a Markov chain targeting
% the joint posterior distribution.

% 4.1. Iterate over MCMC transitions.
for s = 1:n_iteration

    % 4.1.1. Update the discount and survival weights.
    % Extract the current time endowment and random-effect variance.
    T = theta(K+3);
    sigma2_l = theta(K+2)^2;

    % Recalculate lifetime utility weights using the current discount factor.
    rho = theta(K+6);
    discount = rho .^ (age - 60);
    w = discount .* survival_prob;

    % 4.1.2. Calculate how individual effects change lifetime utility.
    % D(i,q,j) = sum_t w(t) * log(T - hours(i,t,q,j)) (N x Q x J).
    D = zeros(N,Q,J);

    % Loop over retirement-choice situations and alternatives.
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

    % 4.1.3. Update individual effects with Metropolis-Hastings.
    % Standard deviation of the normal random-walk proposal distribution.
    delta_e = 0.3;

    % Record whether each individual's proposal is accepted (N x 1).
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

    % Calculate acceptance rate of individual proposals.
    acceptance_rate_e = mean(accepted_e);

    % 4.1.4. Update all 13 population coefficients jointly.
    % Identify unrestricted coefficients in theta: [beta_l; eta_l; alpha_y; alpha_ly].
    gamma_idx = [1:K, K+1, K+4, K+5];
    gamma = theta(gamma_idx);

    % Specify multivariate normal prior gamma ~ N(m_0, V_0).
    m_0 = zeros(K+3,1);
    prior_sd = [10; 3*ones(K-1,1); 0.2; 3; 1];
    V_0 = diag(prior_sd.^2);

    % Specify proposal standard deviations and draw symmetric random-walk proposal.
    proposal_sd_gamma = 0.3 * ...
        [0.02; 0.01*ones(K-1,1); 0.001; 0.005; 0.005];
    proposed_gamma = gamma + proposal_sd_gamma .* randn(size(gamma));

    % Construct proposed full parameter vector.
    proposed_theta = theta;
    proposed_theta(gamma_idx) = proposed_gamma;

    % Evaluate proposed conditional log-likelihood across the sample.
    [log_L_proposed, U_proposed] = ...
        MwGEvalConditionalLikelihood(proposed_theta,e,data,survival_prob);

    % Calculate current and proposed sample conditional log-likelihoods.
    current_ll = sum(log_L_i);
    proposed_ll = sum(log_L_proposed);

    % Calculate current and proposed log-prior densities and MH ratio.
    log_prior_gamma = -0.5 * sum(((gamma - m_0) ./ prior_sd).^2);
    log_prior_proposed_gamma = -0.5 * ...
        sum(((proposed_gamma - m_0) ./ prior_sd).^2);
    log_ratio_gamma = proposed_ll - current_ll ...
        + log_prior_proposed_gamma - log_prior_gamma;

    % Accept or reject proposed population coefficients.
    accepted_gamma = false;
    if log(rand) < min(0,log_ratio_gamma)

        % Update parameters, cached utilities, log-likelihoods, and alpha_l.
        gamma = proposed_gamma;
        theta = proposed_theta;
        log_L_i = log_L_proposed;
        U = U_proposed;

        beta_l = theta(1:K);
        eta_l = theta(K+1);
        alpha_y = theta(K+4);
        alpha_ly = theta(K+5);

        X_ibeta_l = X_i * beta_l;
        age_effect = eta_l * age;
        alpha_l = X_ibeta_l + age_effect + e;

        accepted_gamma = true;

    end

    % 4.1.5. Update the time endowment with Metropolis-Hastings.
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
    [logL_T_proposed,U_T_proposed] = MwGEvalConditionalLikelihood( ...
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

    % 4.1.6. Draw the random-effect variance using Gibbs sampling.
    % Conjugate inverse-gamma update: sigma2_l | e ~ IG(a_0 + N/2, b_0 + 0.5*sum(e.^2)).
    a_0 = 2;
    b_0 = 0.1;
    post_a = a_0 + N / 2;
    post_b = b_0 + 0.5 * sum(e.^2);

    sigma2_l = post_b / randg(post_a);
    sigma_l = sqrt(sigma2_l);
    theta(K+2) = sigma_l;

    % 4.1.7. Update the discount factor with Metropolis-Hastings.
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
    [logL_rho_proposed, U_rho_proposed] = MwGEvalConditionalLikelihood( ...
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

    % 4.1.8. Store the draws, log-likelihood, and acceptance records.
    theta_draws(s,:) = theta(:)';
    log_L_draws(s) = sum(log_L_i);
    acceptance_e(s) = acceptance_rate_e;
    acceptance_gamma(s) = accepted_gamma;
    acceptance_T(s) = accepted_T;
    acceptance_rho(s) = accepted_rho;

end

%% 5. Return the final state and sampling results

% 5.1. Package final chain state, parameter draws, and acceptance histories.
sampling = struct('theta',theta,'e',e,'log_L_i',log_L_i,'U',U, ...
    'theta_draws',theta_draws,'log_L_draws',log_L_draws, ...
    'acceptance_e',acceptance_e,'acceptance_gamma',acceptance_gamma, ...
    'acceptance_T',acceptance_T,'acceptance_rho',acceptance_rho);

end
