%HMCInferenceFour Report and save the HMC results.
%   Run this script after HMCDiagnosticsThree in the same workspace.
%   It reports convergence and energy errors and saves the draws,
%   diagnostics, and run settings in the output MAT-file.

%% 1. Verify prerequisites

% 1.1. Check that convergence diagnostics have been computed.
assert(exist('hmc_stage','var') == 1 && hmc_stage == 3, ...
    'Run HMCDiagnosticsThree.m first in this workspace.');

%% 2. Label the population parameters in their stored order

% 2.1. Build the ten beta_l labels first, followed by the six remaining
%      parameters. sigma_l, T and rho are the model-scale quantities
%      recovered before storing each draw in HMCRunHMCChain.
parameter_names = [arrayfun(@(k) sprintf('beta_l_%d',k),1:10,...
    'UniformOutput',false),{'eta_l','sigma_l','T','alpha_y','alpha_ly',...
        'rho'}].';

%% 3. Display one diagnostic row per population parameter

% 3.1. Display the parameter table using the shared parameter order.
disp(table(parameter_names,rank_split_rhat,bulk_ess,tail_ess, ...
    'VariableNames',{'Parameter','Split_Rhat','Bulk_ESS','Tail_ESS'}));

%% 4. Display the most extreme individual-effect diagnostics

% 4.1. Report the highest R-hat and the lowest bulk and tail ESS across
%      individuals. Each extreme can come from a different person. The
%      result structure below keeps all three diagnostics for each person.
fprintf(['Individual effects: max R-hat %.4f,'...
    'min bulk ESS %.0f, min tail ESS %.0f.\n'],max(effect_rhat),...
        min(effect_bulk_ess),min(effect_tail_ess));

%% 5. Select energy errors from the retained transitions

% 5.1. Extract proposed minus current Hamiltonian energy across retained
%      transitions (one column per chain, including rejected proposals).
retained_energy_errors = energy_errors(burn_in+1:end,:);

%% 6. Count large or nonfinite energy errors in each chain
% The cutoff of 1,000 is a reporting choice in this implementation.
% Neal (2011, Section 4.2) discusses unstable leapfrog trajectories
% and large changes in Hamiltonian energy. The count records numerical
% problems with proposals and complements the mixing diagnostics.

% 6.1. Flag nonfinite energy errors or absolute changes above 1,000 per chain
%      and print the per-chain warning counts.
warning_counts = sum(~isfinite(retained_energy_errors) | ...
    abs(retained_energy_errors)>1000,1);
fprintf('Large or nonfinite retained energy errors: %s\n',...
    mat2str(warning_counts));

%% 7. Package the draws, diagnostics and run settings

% 7.1. Bundle retained draws, full histories, diagnostics, energy errors,
%      acceptance rates, step sizes, and iteration counts into result.
result = struct('draws',retained_draws,'theta_draws',theta_draws,...
    'individual_effect_draws',effect_draws,'rank_split_rhat',...
        rank_split_rhat,'bulk_ess',bulk_ess,'tail_ess',tail_ess,...
            'individual_effect_diagnostics', ...
                [effect_rhat,effect_bulk_ess,effect_tail_ess],...
                    'energy_errors',energy_errors,'acceptance_by_chain',...
                        acceptance_by_chain,'step_sizes',step_sizes, ...
                            'n_iteration',n_iteration,'burn_in',burn_in);

%% 8. Attach the parameter labels to the saved results

% 8.1. Store parameter_names so downstream code can match slices along the
%      third dimension of the population draw arrays to parameter names.
result.parameter_names = parameter_names;

%% 9. Save the results

% 9.1. Protect results saved by another run.
assert(~isfile(output_path), ...
    'The output file already exists. Choose a new output_file.');

% 9.2. Save each result field as a variable in the output MAT-file.
save(output_path,'-struct','result');

% 9.3. Show where the results were saved.
fprintf('Saved HMC results to %s\n',output_path);
