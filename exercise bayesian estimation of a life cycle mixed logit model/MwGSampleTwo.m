%MwGSampleTwo Generate the four Metropolis-within-Gibbs chains.
%   Run this script after MwGSetupOne in the same workspace.
%   It calls MwGRunChain once per chain to generate the draws.
%   Then run MwGDiagnosticsThree.

%% 1. Verify prerequisites and reset the pipeline stage

% 1.1. Require the previous stage from this sampler folder.
assert(exist('mwg_stage','var') == 1 && mwg_stage >= 1 && ...
    strcmp(code_folder,fileparts(mfilename('fullpath'))), ...
    'Run MwGSetupOne.m first in this sampler folder and workspace.');

% 1.2. Mark any previous sampling and diagnostics as out of date.
mwg_stage = 1;

%% 2. Prepare random-number state and storage

% 2.1. Record the random-number state for restoration.
previous_rng = rng;

% 2.2. Reserve one result record per chain.
chain_results = cell(n_chains,1);

%% 3. Initialize and sample each chain

% 3.1. Record the current working folder so helper files resolve locally.
previous_folder = pwd;

% 3.2. Run all chains inside the sampler folder and restore state on exit.
try
    cd(code_folder);

    % Run the chains one at a time.
    for chain_id = 1:n_chains

        % Show which chain is currently running.
        fprintf('Original MCMC chain %d of %d\n',chain_id,n_chains);

        % Run one complete chain and store its result. MwGRunChain
        % sets the seed, checks the initial likelihood, runs estimation,
        % and keeps the draws after burn-in. During estimation, the
        % 13 population coefficients are proposed together in one step.
        chain_results{chain_id} = MwGRunChain(chain_id, ...
            n_iteration,burn_in,model);
    end

catch run_error
    cd(previous_folder);

    % Restore the previous random-number state if an error occurred.
    rng(previous_rng);

    % Report the error that interrupted the run.
    rethrow(run_error);
end

% 3.3. Restore the original folder and random-number state.
cd(previous_folder);
rng(previous_rng);

%% 4. Finalize the pipeline stage

% 4.1. Record that sampling is complete.
mwg_stage = 2;
