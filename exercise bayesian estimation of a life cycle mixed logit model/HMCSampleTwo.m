%HMCSampleTwo Generate and combine the four HMC chains.
%   Run this script after HMCSetupOne.m in the same workspace.
%   It calls the HMCRunHMCChain function once per chain and combines
%   the outputs. Then run HMCDiagnosticsThree.

%% 1. Verify prerequisites and reset the pipeline stage

% 1.1. Check that the model has been prepared.
assert(exist('hmc_stage','var') == 1 && hmc_stage >= 1, ...
    'Run HMCSetupOne.m first in this workspace.');

% 1.2. Mark any previous sampling and diagnostics as out of date.
hmc_stage = 1;

%% 2. Prepare storage and random-number state

% 2.1. Reserve one cell for the results of each chain.
chain_results = cell(n_chains,1);

% 2.2. Record the current random-number state so it can be restored later.
previous_rng = rng;

%% 3. Initialize and sample each chain

% 3.1. Run the chains sequentially and restore the RNG state on exit.
try
    % Run the chains one at a time.
    for chain_id = 1:n_chains

        % Give this chain its own reproducible random seed.
        rng(20261230 + chain_id,'twister');

        % Show which chain is currently running.
        fprintf('Joint HMC chain %d of %d\n',chain_id,n_chains);

        % Run one complete chain in HMCRunHMCChain.m. The function draws
        % the starting position, evaluates its potential and gradient,
        % then generates joint proposals using leapfrog steps.
        %
        % The five outputs are, in order:
        %   1. Population parameter draws, including burn-in.
        %   2. Individual-effect draws after burn-in.
        %   3. Hamiltonian energy error for each transition.
        %   4. Mean acceptance rate after burn-in.
        %   5. Final baseline leapfrog step size.
        [chain_theta_draws, chain_effect_draws, chain_energy_errors, ...
            chain_acceptance_rate, chain_step_size] = HMCRunHMCChain( ...
                theta_reference, population_scale, model, prior, ...
                n_iteration, burn_in);

        % Keep the five outputs together in this chain's result record.
        chain_results{chain_id} = struct( ...
            'theta_draws', chain_theta_draws, ...
            'effect_draws', chain_effect_draws, ...
            'energy_errors', chain_energy_errors, ...
            'acceptance_rate', chain_acceptance_rate, ...
            'step_size', chain_step_size);
    end

catch run_error
    % Restore the previous random-number state if a chain fails.
    rng(previous_rng);

    % Report the error that stopped the chain.
    rethrow(run_error);
end

% 3.2. Restore the previous random-number state after all chains finish.
rng(previous_rng);

%% 4. Combine the chain outputs

% 4.1. Allocate combined output arrays across iterations, chains, and parameters.
% Allocate one population draw per iteration, chain, and parameter.
theta_draws = zeros(n_iteration,n_chains,16);

% Allocate one individual-effect draw per retained iteration, chain,
% and individual. HMCRunHMCChain has already removed burn-in here.
effect_draws = zeros(n_iteration-burn_in,n_chains,model.n);

% Allocate one Hamiltonian energy error per iteration and chain.
energy_errors = zeros(n_iteration,n_chains);

% Allocate one retained acceptance rate per chain.
acceptance_by_chain = zeros(n_chains,1);

% Allocate one final baseline leapfrog step size per chain.
step_sizes = zeros(n_chains,1);

% 4.2. Copy each chain's results into its position in the combined arrays.
for chain_id = 1:n_chains

    % Read the result record for this chain.
    chain = chain_results{chain_id};

    % Insert the population draws along the chain dimension.
    theta_draws(:,chain_id,:) = reshape(chain.theta_draws, ...
        n_iteration,1,16);

    % Insert the retained individual effects along the chain dimension.
    effect_draws(:,chain_id,:) = reshape(chain.effect_draws, ...
        n_iteration-burn_in,1,model.n);

    % Store the energy errors in this chain's column.
    energy_errors(:,chain_id) = chain.energy_errors;

    % Store the retained acceptance rate for this chain.
    acceptance_by_chain(chain_id) = chain.acceptance_rate;

    % Store the final baseline step size for this chain.
    step_sizes(chain_id) = chain.step_size;
end

% 4.3. Release the per-chain copies after assembling the combined arrays.
clear chain_results chain chain_theta_draws chain_effect_draws

%% 5. Finalize the pipeline stage

% 5.1. Record that sampling is complete.
hmc_stage = 2;
