%BMwGInferenceFour Report and save the Metropolis-within-Gibbs results.
%   Run this script after BMwGDiagnosticsThree in the same workspace.
%   It computes per-chain posterior means and standard deviations,
%   reports convergence diagnostics, and saves the results.

%% 1. Verify prerequisites

% 1.1. Require the previous stage from this sampler folder.
assert(exist('bmwg_stage','var') == 1 && bmwg_stage >= 3 && ...
    strcmp(code_folder,fileparts(mfilename('fullpath'))), ...
    'Run BMwGDiagnosticsThree.m first in this sampler folder and workspace.');

% 1.2. Protect results saved by another run.
assert(~isfile(output_path), ...
    'The output file already exists. Choose a new output_file.');

%% 2. Summarize and display per-chain posterior results

% 2.1. Summarize and display each chain using its retained draws.
for chain_id = 1:n_chains

    % Extract retained draws for the current chain.
    retained_draws = chain_results{chain_id}.retained_draws;

    % Calculate the posterior mean and standard deviation by parameter.
    chain_results{chain_id}.posterior_mean = mean(retained_draws,1)';
    chain_results{chain_id}.posterior_sd = std(retained_draws,0,1)';
    chain_results{chain_id}.parameter_names = parameter_names;

    % Display this chain's posterior summary.
    fprintf('Posterior summary for chain %d of %d\n',chain_id,n_chains);
    results_table = table( ...
        parameter_names, ...
        chain_results{chain_id}.posterior_mean, ...
        chain_results{chain_id}.posterior_sd, ...
        'VariableNames', ...
        {'Parameter','PosteriorMean','PosteriorSD'});

    % Display the estimation results.
    disp(results_table);
end

% 2.2. Display the convergence diagnostics in the Command Window.
disp(diagnostics);

%% 3. Save the results

% 3.1. Save the retained draws, diagnostics, individual chain results,
%      and iteration settings in the output MAT-file.
save(output_path,'draws','diagnostics','chain_results', ...
    'n_iteration','burn_in','parameter_names','rank_split_rhat', ...
    'bulk_ess','tail_ess');

% 3.2. Show where the results were saved.
fprintf('Saved four-block mcmc results to %s\n',output_path);
