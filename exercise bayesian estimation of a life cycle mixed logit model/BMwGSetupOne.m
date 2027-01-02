%BMwGSetupOne Set the run options and prepare the retirement-choice model.
%   Run this script first. It loads the data and prepares the shared
%   model inputs and baseline values. Then run BMwGSampleTwo in
%   the same workspace.

%% 1. Initialize the pipeline stage

% 1.1. Mark this run as incomplete until model setup succeeds.
bmwg_stage = 0;

%% 2. Set the chain lengths and output filename

% 2.1. Set the total number of iterations per chain, including burn-in.
n_iteration = 10000;

% 2.2. Set the number of initial draws to discard from each chain.
burn_in = 1000;

% 2.3. Set the number of chains to run.
n_chains = 4;

% 2.4. Name the MAT-file that will hold the results.
output_file = 'BMwGResults.mat';

% 2.5. Require a single integer of at least four for the iteration count.
validateattributes(n_iteration,{'numeric'},{'scalar','integer','>=',4});

% 2.6. Require a nonnegative integer for burn-in and leave at least four
%      retained draws per chain for the split diagnostics.
validateattributes(burn_in,{'numeric'}, ...
    {'scalar','integer','>=',0,'<=',n_iteration-4});

% 2.7. Find the folder containing this runner.
code_folder = fileparts(mfilename('fullpath'));

% 2.8. Build the full path to the output file in the same folder.
output_path = fullfile(code_folder,output_file);

% 2.9. Check that the data file is beside the runner.
assert(isfile(fullfile(code_folder,'data.mat')), ...
    'Expected data.mat beside this file.');

% 2.10. Stop if a results file already exists at the chosen path.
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

% 3.8. Number of alternatives.
J = 3;

%% 4. Maximum observed working hours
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

    % Current retirement-choice situation.
    ages_loop = ages(q);

    % Loop over retirement alternatives.
    for j = 1:J

        % Current retirement alternative.
        alternatives_loop = alternatives{j};

        % Extract the corresponding working-hours path.
        hours_name = sprintf('h_i_t_%d%s',ages_loop,alternatives_loop);
        hours = data.(hours_name);

        % Update the maximum observed working hours.
        max_hours = max(max_hours,max(hours(:)));

    end

end

%% 5. Initialize population-level parameters

% 5.1. Set starting values for the MCMC algorithm based on Kantarcı et al. (2025).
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

% 5.2. Extract the individual parameters from theta.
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
% Each individual has a single random effect that remains fixed across all
% three retirement-choice situations. These effects are initialized at zero
% and subsequently updated using a Metropolis-Hastings step within the MCMC
% algorithm.

% 6.1. Initialize individual-specific random effects at zero.
e = zeros(N,1);

% 6.2. Compute the variance of the individual-specific random effect.
sigma2_l = sigma_l^2;

%% 7. Verify initialization

% 7.1. Count the population-level parameters.
P = length(theta);

% 7.2. Confirm that the parameter vector has the expected length.
assert(P == K + 6);

% 7.3. Confirm that there is one random effect per individual.
assert(length(e) == N);

% 7.4. Confirm that the standard deviation of the random effect is positive.
assert(sigma2_l > 0);

% 7.5. Confirm that total available time exceeds the maximum observed
%      working hours, ensuring strictly positive leisure.
assert(T > max_hours, ...
    'Initial T must exceed the maximum observed working hours.');

% 7.6. Confirm that the discount factor is positive.
assert(rho > 0);

% 7.7. Report successful completion of the initialization.
disp('MCMC initialization completed.');

% 7.8. Return the model inputs needed by the chain functions.
model = struct( ...
    'data',data,'X_i',X_i,'N',N,'K',K,'age',age, ...
    'choice',choice,'Q',Q,'J',J,'max_hours',max_hours, ...
    'theta',theta,'e',e);

%% 8. Finalize the pipeline stage

% 8.1. Record that the model is ready for sampling.
bmwg_stage = 1;
