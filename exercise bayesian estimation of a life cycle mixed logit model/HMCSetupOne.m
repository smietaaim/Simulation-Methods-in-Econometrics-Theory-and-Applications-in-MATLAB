%HMCSetupOne Set the run options and prepare the retirement-choice model.
%   Run this script first. It loads the data, sets the priors and
%   reference values, constructs the population scaling, and checks
%   the gradient. Then run HMCSampleTwo in the same workspace.
%
%   See also HMCSampleTwo, HMCEvalJointLogPosterior, HMCEvalScaledLogPosterior.

%% 1. Initialize the pipeline stage

% 1.1. Mark this run as incomplete until model setup succeeds.
hmc_stage = 0;

%% 2. Set the chain lengths and output filename

% 2.1. Set the total number of iterations per chain, including burn-in.
n_iteration = 10000;

% 2.2. Set the number of initial draws to discard from each chain.
burn_in = 1000;

% 2.3. Set the number of chains to run.
n_chains = 4;

% 2.4. Set the MAT-file that the final script will save.
output_file = 'HMCResults.mat';

% 2.5. Keep at least four retained draws per chain for the split diagnostics.
validateattributes(n_iteration,{'numeric'},{'scalar','integer','>=',4});
validateattributes(burn_in,{'numeric'}, ...
    {'scalar','integer','>=',0,'<=',n_iteration-4});

% 2.6. Resolve paths and verify input and output file availability.
code_folder = fileparts(mfilename('fullpath'));
output_path = fullfile(code_folder,output_file);
assert(isfile(fullfile(code_folder,'data.mat')), ...
    'Expected data.mat beside this file.');
assert(~isfile(output_path), ...
    'The output file already exists. Choose a new output_file.');

%% 3. Load the data and define sample dimensions

% 3.1. Load the retirement-choice dataset.
data = load(fullfile(fileparts(mfilename('fullpath')),'data.mat'));

% 3.2. X_i: N x K matrix of observed individual characteristics.
X_i = data.X_i;

% 3.3. Number of individuals.
N = size(X_i,1);

% 3.4. Number of observed-characteristic coefficients.
K = size(X_i,2);

% 3.5. Age grid: 1 x 41 vector containing ages 60,...,100.
age = data.t(:)';

% 3.6. Observed retirement choices: N x Q matrix of observed retirement choices,
%      where column q corresponds to the retirement-age regimes 61, 63, and 65.
%      Choices are coded as 1 = E, 2 = P, and 3 = L.
choice = [data.choice_at_age_regime_61, ...
          data.choice_at_age_regime_63, ...
          data.choice_at_age_regime_65];

% 3.7. Number of choice situations.
Q = size(choice,2);

% 3.8. Number of alternatives: three alternatives are available in every situation.
J = 3;

%% 4. Find the maximum observed working hours

% Leisure equals total available time minus working hours.
% Since utility contains log leisure, leisure must be strictly positive.
% Working hours are fixed throughout the MCMC algorithm, so the maximum
% observed working hours are calculated only once.

% 4.1. Define retirement-choice situations and alternatives.
ages = [61,63,65];
alternatives = {'E','P','L'};

% 4.2. Initialize maximum observed working hours.
max_hours = 0;

% 4.3. Loop over retirement-choice situations and alternatives to find the
%      maximum observed working hours.
for q = 1:Q

    % Read the current regime number.
    ages_loop = ages(q);

    % Loop over retirement alternatives.
    for j = 1:J

        % Read the current alternative's letter.
        alternatives_loop = alternatives{j};

        % Construct the data field for its hours profile.
        hours_name = sprintf('h_i_t_%d%s',ages_loop,alternatives_loop);

        % Read the profile for every person and age.
        hours = data.(hours_name);

        % Keep the largest hours observed so far.
        max_hours = max(max_hours,max(hours(:)));

    end

end

%% 5. Initialize population-level parameters

% 5.1. Reference values from the original sampler, based on Kantarcı et al. (2025).
theta = [-7.01; % beta_l(1)
         -0.19; % beta_l(2)
         -0.75; % beta_l(3)
         -0.04; % beta_l(4)
          0.03; % beta_l(5)
          0.06; % beta_l(6)
          0.04; % beta_l(7)
          0.05; % beta_l(8)
         -0.08; % beta_l(9)
          0.19; % beta_l(10)
          0.10; % eta_l
          0.42; % sigma_l
         50.19; % T
         -0.57; % alpha_y
          0.23; % alpha_ly
          1.02  % rho
          ];

% 5.2. Extract the parameters from theta.
beta_l   = theta(1:K); % Coefficients for observed leisure preferences
eta_l    = theta(K+1); % Effect of age on leisure preferences
sigma_l  = theta(K+2); % Std. dev. of the individual random effect
T        = theta(K+3); % Total weekly time endowment
alpha_y  = theta(K+4); % Marginal utility of income
alpha_ly = theta(K+5); % Income-leisure interaction
rho      = theta(K+6); % Discount factor

%% 6. Initialize individual-specific random effects

% Following the hierarchical Bayesian framework of Train (2009),
% individual-specific heterogeneity is explicitly incorporated into the
% posterior sampling procedure:
%
%     e_i ~ N(0,sigma_l^2).
%
% Each individual has a single effect shared across the three choice
% situations. Zero effects give the reference point used for HMC scaling.

% 6.1. Initialize individual-specific random effects at zero.
e = zeros(N,1);

% 6.2. Compute the variance of the individual-specific random effect.
sigma2_l = sigma_l^2;

%% 7. Verify initialization

% 7.1. Count the population-level parameters.
P = length(theta);

% 7.2. Confirm that the parameter vector has the expected length.
assert(P == K + 6);

% 7.3. Require one reference effect per person.
assert(length(e) == N);

% 7.4. Require a positive individual-effect variance.
assert(sigma2_l > 0);

% 7.5. Keep leisure positive in every observed profile.
assert(T > max_hours, ...
    'Initial T must exceed the maximum observed working hours.');

% 7.6. Check that the reference discount factor can be logged.
assert(rho > 0);

%% 8. Set survival probabilities and priors for the retirement-choice model

% 8.1. Survival to each age conditional on being alive at age 60.
survival_prob = [1.0000 0.9943 0.9878 0.9809 0.9733 0.9650 0.9564 ...
                 0.9468 0.9367 0.9258 0.9138 0.9008 0.8865 0.8705 ...
                 0.8536 0.8352 0.8152 0.7933 0.7698 0.7449 0.7173 ...
                 0.6864 0.6529 0.6173 0.5791 0.5385 0.4943 0.4491 ...
                 0.4027 0.3545 0.3076 0.2612 0.2188 0.1779 0.1406 ...
                 0.1071 0.0808 0.0586 0.0405 0.0277 0.0186];

% 8.2. Initialize normal prior means at zero and set log(T - max_hours) prior mean.
prior.mean = zeros(P,1);
prior.mean(K+3) = log(10);

% 8.3. List prior scales in population parameter order.
prior.sd = [10; 3*ones(K-1,1); 0.2; 1; 1.5; 3; 1; 0.1];

% 8.4. Exclude the random-effect variance coordinate from the normal priors
%      and set its inverse-gamma shape and scale parameters.
prior.index = [1:K+1 K+3:P];
prior.variance_shape = 2;
prior.variance_scale = 0.1;

%% 9. Prepare the same model for HMC

% The model above is on the original Gibbs scale. The calculations
% below organize the same data and construct the sampler coordinates.

% 9.1. Pass numeric covariates to the vectorized likelihood.
model.x = double(X_i);

% 9.2. Record the number of people.
model.n = N;

% 9.3. Store ages as a column for matrix products over age.
model.age = double(age(:));

% 9.4. Align survival with the age column.
model.survival = survival_prob(:);

%% 10. Allocate the choice and profile arrays

% Each person has a choice observation under the age regimes 61,
% 63 and 65. Each observation has three alternatives and an hours
% and income profile over the age grid. The profile arrays use
% person x regime x alternative x age. chosen stores one recorded
% alternative code per person and regime.

% 10.1. Reuse the number of observed regimes and regime labels.
n_regimes = Q;
regimes = ages;

% 10.2. Count person-regime observations and ages in each profile.
n_choices = model.n*n_regimes;
n_ages = numel(model.age);

% 10.3. Allocate person-by-regime-by-alternative-by-age hours and log income
%       profiles, plus one chosen alternative per person and regime.
hours = zeros(model.n,n_regimes,3,n_ages);
income = hours;
chosen = zeros(model.n,n_regimes);

%% 11. Read the choices and alternative profiles

% Codes 1, 2 and 3 correspond to E, P and L in that order. The
% regime number identifies the recorded choice, and the number
% combined with the alternative letter identifies its profile.
% For example, 61E gives h_i_t_61E and y_i_t_61E. Take logs of
% income here because the utility uses log income.

% 11.1. Populate observed choices, hours profiles, and log income profiles.
for regime_index = 1:n_regimes

    % Copy the observed choices for this regime.
    chosen(:,regime_index) = double(choice(:,regime_index));
    for alternative_index = 1:3

        % Pair the regime number with the alternative letter for the data fields.
        suffix = sprintf('%d%c',regimes(regime_index), ...
            alternatives{alternative_index});

        % Align the hours matrix with its four-dimensional slice.
        hours(:,regime_index,alternative_index,:) = ...
            reshape(double(data.(['h_i_t_' suffix])), ...
            model.n,1,1,n_ages);

        % Take logs and store the matching income profile.
        income(:,regime_index,alternative_index,:) = ...
            reshape(log(double(data.(['y_i_t_' suffix]))), ...
            model.n,1,1,n_ages);

    end
end

%% 12. Find the chosen row for each choice observation

% MATLAB stacks the person-regime rows for each alternative in
% consecutive blocks. Moving to the next alternative's block adds
% n_choices to the row index. If observation r chose P (code 2),
% its chosen row is r + n_choices.

% 12.1. Number the person-regime observations within each alternative block.
choice_rows = (1:n_choices).';

% 12.2. Locate the row for each observed choice.
selected = choice_rows+(chosen(:)-1)*n_choices;

%% 13. Find the two unchosen rows for each observation

% Start each row with codes 1, 2 and 3. Replace the chosen code
% with 4 so it sorts to the end. Use the first two columns to
% locate the unchosen rows. In the P example, E is in row r and
% L is in row r + 2*n_choices.

% 13.1. Start every observation with all three alternative codes.
remaining = repmat(1:3,n_choices,1);

% 13.2. Mark the chosen code with a value that sorts last.
remaining(remaining==chosen(:)) = 4;

% 13.3. Move the chosen code to the end of the row.
remaining = sort(remaining,2);

% 13.4. Locate the rows for the two unchosen alternatives.
other = choice_rows+(remaining(:,1:2)-1)*n_choices;

%% 14. Align the chosen and unchosen age profiles

% The reshaped arrays have one profile per row and one column per
% age. other(:) stacks the first unchosen comparison for every
% observation and then stacks the second comparison. Repeat selected
% in the same two blocks so every unchosen row has its own baseline.

% 14.1. Stack the hours profiles while keeping age in columns.
hours = reshape(hours,[],n_ages);

% 14.2. Stack log income in the same order as hours.
income = reshape(income,[],n_ages);

% 14.3. Reuse the maximum hours calculated above.
model.maxHours = max_hours;

%% 15. Store the quantities used in the utility calculation

% Store maxHours minus observed hours in both hours arrays. The
% posterior adds T - maxHours to recover T minus observed hours,
% the leisure for that alternative and age.

% 15.1. Repeat the chosen hours offset for both comparisons.
model.hoursSelected = model.maxHours-hours(repmat(selected,2,1),:);

% 15.2. Store the corresponding offsets for unchosen alternatives.
model.hoursOther = model.maxHours-hours(other(:),:);

% 15.3. Repeat the chosen log income profile for both comparisons.
model.ySelected = income(repmat(selected,2,1),:);

% 15.4. Store the corresponding unchosen log incomes.
model.yOther = income(other(:),:);

% 15.5. Precompute the unchosen-minus-chosen log income difference.
model.deltaIncome = model.yOther-model.ySelected;

%% 16. Construct the HMC reference point

% Map the reference point into HMC coordinates. The standardized
% individual effects are zero at this reference point.

% 16.1. Start from the original Gibbs reference vector.
theta_reference = theta;

% 16.2. Take logs of sigma_l, the positive time gap, and rho.
theta_reference([K+2 K+3 K+6]) = ...
    log([sigma_l; T-max_hours; rho]);

%% 17. Evaluate probabilities and utility derivatives at the reference point

% 17.1. Evaluate probabilities and utility gradients with zero effects.
[~,~,probability,utility_gradient] = ...
    HMCEvalJointLogPosterior(theta_reference,zeros(model.n,1),model,prior);

%% 18. Weight each utility derivative by its choice probability

% probability(:) puts the probabilities in the same row order as
% utility_gradient. Multiplying weights every row by the probability
% of its unchosen alternative. The chosen utility is the baseline
% with a relative utility derivative of zero.

% 18.1. Multiply each row of utility_gradient by its unchosen choice probability.
weighted_gradient = reshape(probability(:).*utility_gradient,[],16);

%% 19. Combine comparisons within each person and regime

% Restore the dimensions person x regime x comparison x parameter
% and sum along dimension 3 to combine the two comparisons for each
% observation. Flatten the person and regime dimensions again so the
% result has one row per observation and 16 columns.

% 19.1. Sum the two unchosen comparisons for each person-regime observation.
mean_gradient = reshape(sum( ...
    reshape(weighted_gradient,model.n,3,2,16),3),[],16);

%% 20. Assemble the local likelihood curvature

% The first product sums the probability-weighted outer products of
% the utility gradients. The second sums the outer products of the
% observation-level mean gradients. The difference is the logit
% covariance term used to approximate local likelihood curvature.

% 20.1. Compute the logit covariance term approximating local curvature.
precision = utility_gradient.'*weighted_gradient ...
    - mean_gradient.'*mean_gradient;

%% 21. Add prior-based precision for scaling

% A normal prior contributes a precision of 1 divided by its
% variance. For log(sigma_l), the utility gradient at z_i = 0 is
% zero because the individual effect is sigma_l*z_i. This code uses
% 4 for that coordinate in the scaling matrix. The variance prior
% in HMCEvalJointLogPosterior still defines the posterior density.

% 21.1. Convert normal prior standard deviations to precisions for scaling.
prior_precision = 1./prior.sd.^2;

% 21.2. Set the scaling entry for log(sigma_l) at the reference point.
prior_precision(12) = 4;

%% 22. Convert the precision into a fixed coordinate map

% Add prior precision to the diagonal. chol returns the upper
% triangular factor R for which R'*R equals the combined precision.
% The backslash solves R*population_scale = I. The sampler maps q
% back by computing theta_reference + population_scale*q.
%
% All chains use this same map throughout the run. See Neal
% (2011, Section 4.1) for coordinate rescaling. Before handing the
% map to the sampler, check the gradient in the scaled coordinates.

% 22.1. Compute the upper-triangular Cholesky scaling factor.
population_scale = chol(precision+diag(prior_precision))\eye(16);

%% 23. Choose a test point in sampler coordinates

% Zero population coordinates map to theta_reference. The individual
% coordinates are deterministic sine values, which exercise terms
% involving the effects without advancing the random-number generator.

% 23.1. Choose a fixed point with nonzero effects to test the gradient.
position = [zeros(16,1);sin((1:model.n).')];

% 23.2. Evaluate its analytical gradient.
[~,gradient] = HMCEvalScaledLogPosterior(position,theta_reference, ...
    population_scale,model,prior);

%% 24. Verify analytical gradients against central finite differences

% The first 16 columns vary one population coordinate at a time
% and hold the individual coordinates fixed. The last column holds
% the population coordinates fixed and varies the individual
% coordinates together along a deterministic cosine direction.

% 24.1. Build the 17 test directions and check directional derivatives.
directions = [eye(16),zeros(16,1); ...
    zeros(model.n,16),cos((1:model.n).')/sqrt(model.n)];
for direction_index = 1:size(directions,2)

    % Select the column for the current derivative check.
    direction = directions(:,direction_index);

    % Evaluate the posterior just ahead of the test position.
    log_posterior_plus = HMCEvalScaledLogPosterior(position+1e-5*direction,...
        theta_reference,population_scale,model,prior);

    % Evaluate the posterior just behind the test position.
    log_posterior_minus = HMCEvalScaledLogPosterior(position-1e-5*direction,...
        theta_reference,population_scale,model,prior);

    % Approximate the slope by central differences.
    numeric_derivative = (log_posterior_plus-log_posterior_minus)/2e-5;

    % Project the analytical gradient onto the same direction.
    analytic_derivative = gradient.'*direction;

    % Stop before sampling if the derivative check fails.
    assert(abs(numeric_derivative-analytic_derivative) ...
        <1e-5+1e-6*abs(analytic_derivative), ...
        'Joint gradient check failed.');

end

%% 25. Finalize the pipeline stage

% 25.1. Record that the model is ready for sampling.
hmc_stage = 1;
