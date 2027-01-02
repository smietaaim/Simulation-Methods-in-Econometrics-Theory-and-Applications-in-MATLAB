function [log_posterior,gradient,probability,utility_gradient] = ...
    HMCEvalJointLogPosterior(theta_transformed,z_i,model,prior)
%HMCEvalJointLogPosterior Evaluate the joint log posterior and its gradient.
%   Given the transformed population parameters and standardized
%   individual effects, compute the conditional choice log-likelihood
%   and combine it with the log prior. Return the log posterior and
%   its analytical gradient.
%
%   HMCEvalScaledLogPosterior calls this function to evaluate the target.
%   HMCSetupOne also uses the choice probabilities and utility
%   derivatives returned by this function to construct the scaling matrix.

%% 1. Initialize the outputs

% 1.1. Begin with a log density of -Inf and a zero gradient. If a parameter or
%      utility check fails below, the function returns these defaults.
log_posterior = -Inf;
gradient = zeros(16+model.n,1);

% 1.2. Start the probability and utility-derivative arrays empty until
%      the valid evaluation is complete or requested.
probability = [];
utility_gradient = [];

%% 2. Convert the log coordinates into positive model quantities
% Entry 13 is log(T - maxHours), so exponentiating gives the extra time
% above the maximum observed hours. Entry 12 gives sigma_l, the standard
% deviation of the individual leisure effects. Entry 16 is log(rho) and
% enters the age weights in Section 4.

% 2.1. Recover the positive gap between available time and maximum hours.
excess_T = exp(theta_transformed(13));

% 2.2. Recover the positive individual-effect standard deviation.
sigma_l = exp(theta_transformed(12));

% 2.3. Compute the reciprocal variance directly from log(sigma_l).
inverse_variance = exp(-2*theta_transformed(12));

%% 3. Calculate the log priors

% 3.1. Center the population coordinates at their prior means and divide
%      by their prior standard deviations.
standardized_theta = (theta_transformed-prior.mean)./prior.sd;

% 3.2. Combine normal log priors for parameters in prior.index, standard
%      normal log priors for z_i, and the Jacobian-adjusted inverse-gamma
%      log prior for log(sigma_l).
log_prior = -0.5*(sum(standardized_theta(prior.index).^2)+sum(z_i.^2)) ...
    -2*prior.variance_shape*theta_transformed(12) ...
        -prior.variance_scale*inverse_variance;

% 3.3. Verify that the prior and positive quantities are finite and valid.
if ~isfinite(log_prior) || ~isfinite(excess_T) || excess_T <= 0 || ...
    ~isfinite(sigma_l) || sigma_l <= 0
    return;
end

%% 4. Build the age weights and recover leisure profiles

% 4.1. Combine discounting from age 60 with survival at each age.
weight = exp(theta_transformed(16)*(model.age-60)).*model.survival;

% 4.2. Recover T minus hours for the chosen and unchosen alternatives.
leisure_chosen = model.hoursSelected+excess_T;
leisure_other = model.hoursOther+excess_T;

% 4.3. Compute log leisure for the observed choice and alternatives.
log_leisure_chosen = log(leisure_chosen);
log_leisure_other = log(leisure_other);

%% 5. Take differences relative to the chosen alternative

% 5.1. Subtract chosen log leisure from unchosen log leisure.
delta_log_leisure = log_leisure_other-log_leisure_chosen;

% 5.2. Take the unchosen-minus-chosen log-income by log-leisure interaction.
delta_interaction = log_leisure_other.*model.yOther ...
    -log_leisure_chosen.*model.ySelected;

%% 6. Construct each person's leisure preference

% 6.1. Compute alpha_l = X_i * beta_l + sigma_l * z_i and repeat across
%      all six unchosen comparison blocks (Train, 2009, ch. 12).
leisure_preference = repmat(model.x*theta_transformed(1:10)+sigma_l*...
    z_i,6,1);

%% 7. Sum over ages and assemble the relative utilities

% 7.1. Sum weighted differences over ages for leisure, age, income, and
%      the income-leisure interaction.
leisure_term = delta_log_leisure*weight;
age_term = delta_log_leisure*(weight.*model.age);
income_term = model.deltaIncome*weight;
interaction_term = delta_interaction*weight;

% 7.2. Combine the four weighted terms into relative systematic utilities
%      and verify finiteness.
utility_difference = leisure_preference.*leisure_term ...
    +theta_transformed(11)*age_term ...
    +theta_transformed(14)*income_term+theta_transformed(15)*...
    interaction_term;
if any(~isfinite(utility_difference))
    return;
end

%% 8. Compute the conditional choice probabilities

% 8.1. Reshape relative utilities as person x regime x comparison and
%      stabilize with the largest utility including zero.
relative_utility = reshape(utility_difference,model.n,3,2);
utility_shift = max(0,max(relative_utility,[],3));

% 8.2. Exponentiate shifted unchosen utilities, include the chosen baseline
%      in the denominator, and normalize.
numerator = exp(relative_utility-utility_shift);
denominator = exp(-utility_shift)+sum(numerator,3);
probability = numerator./denominator;

%% 9. Compute the log likelihood and the choice score

% 9.1. Add the log-likelihood across people and regimes to the log prior.
log_posterior = log_prior-sum(utility_shift(:)+log(denominator(:)));

% 9.2. Flatten the negative unchosen probabilities in comparison row order.
choice_score = -probability(:);

%% 10. Differentiate utility with respect to log(T - maxHours)

% 10.1. Differentiate unchosen and chosen log leisure with respect to the
%       log time gap and take differences.
time_other = excess_T./leisure_other;
time_chosen = excess_T./leisure_chosen;
delta_time = time_other-time_chosen;

% 10.2. Apply the log-leisure derivatives to the interaction term and sum
%       all time-gap utility derivatives across ages.
delta_time_interaction = time_other.*model.yOther-time_chosen.*...
    model.ySelected;
time_leisure = delta_time*weight;
time_utility = leisure_preference.*time_leisure ...
    +theta_transformed(11)*(delta_time*(weight.*model.age)) ...
        +theta_transformed(15)*(delta_time_interaction*weight);

%% 11. Differentiate utility with respect to log(rho)

% 11.1. Differentiate the age weights with respect to log(rho) and combine
%       the resulting derivatives across all four utility terms.
discount_weight = weight.*(model.age-60);
discount_leisure = delta_log_leisure*discount_weight;
discount_utility = leisure_preference.*discount_leisure+...
    theta_transformed(11)*(delta_log_leisure*(discount_weight.*...
        model.age))+theta_transformed(14)*(model.deltaIncome*...
            discount_weight)+theta_transformed(15)*...
                (delta_interaction*discount_weight);

%% 12. Aggregate the likelihood derivatives for each person

% 12.1. Sum weighted leisure score contributions across the six comparisons
%       per person and scale by sigma_l.
effect_score = sigma_l*sum(reshape(choice_score.*...
    leisure_term,model.n,6),2);

%% 13. Assemble the population gradient

% 13.1. Initialize the population gradient with normal-prior derivatives.
gradient(1:16) = -standardized_theta./prior.sd;

% 13.2. Add likelihood score contributions for beta_l and eta_l.
gradient(1:10) = gradient(1:10)+ ...
    model.x.'*sum(reshape(choice_score.*leisure_term,model.n,6),2);
gradient(11) = gradient(11)+choice_score.'*age_term;

% 13.3. Replace position 12 with the variance prior derivative plus the
%       likelihood score for log(sigma_l).
gradient(12) = -2*prior.variance_shape ...
    +2*prior.variance_scale*inverse_variance+effect_score.'*z_i;

% 13.4. Add likelihood score contributions for log(T - maxHours), alpha_y,
%       alpha_ly, and log(rho).
gradient(13:16) = gradient(13:16)+...
    [time_utility,income_term,interaction_term,discount_utility].'*...
        choice_score;

%% 14. Append the gradient for the individual effects

% 14.1. Combine each person's likelihood derivative with the standard
%       normal prior derivative -z_i.
gradient(17:end) = effect_score-z_i;

%% 15. Return the utility derivatives for HMC scaling

% 15.1. Assemble the unweighted utility Jacobian when requested by HMCSetupOne.
if nargout >= 4
    utility_gradient = [repmat(model.x,6,1).*leisure_term,age_term, ...
        repmat(sigma_l*z_i,6,1).*leisure_term,time_utility,income_term,...
            interaction_term,discount_utility];
end

end
