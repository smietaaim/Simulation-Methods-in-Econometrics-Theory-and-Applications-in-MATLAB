%BMwGDiagnosticsThree Combine the draws and calculate convergence diagnostics.
%   Run this script after BMwGSampleTwo in the same workspace.
%   It computes convergence diagnostics from the retained draws.
%   Then run BMwGInferenceFour to report and save the results.

%% 1. Verify prerequisites and reset the pipeline stage

% 1.1. Require the previous stage from this sampler folder.
assert(exist('bmwg_stage','var') == 1 && bmwg_stage >= 2 && ...
    strcmp(code_folder,fileparts(mfilename('fullpath'))), ...
    'Run BMwGSampleTwo.m first in this sampler folder and workspace.');

% 1.2. Mark any previous diagnostics as out of date.
bmwg_stage = 2;

%% 2. Stack and validate retained draws

% 2.1. Extract the matrix of retained population draws from each chain.
chain_matrices = cellfun(@(x) x.retained_draws,chain_results, ...
    'UniformOutput',false);

% 2.2. Stack the matrices and reorder the dimensions as iteration,
%      chain, and population parameter.
draws = permute(cat(3,chain_matrices{:}),[1,3,2]);

% 2.3. Check the dimensions and verify that all retained draws are finite.
assert(isequal(size(draws),[n_iteration-burn_in,n_chains,16]) ...
    && all(isfinite(draws(:))), 'Unexpected retained draws.');

% 2.4. Label the population parameters in draw-column order.
parameter_names = [ ...
    compose("beta_l_%d",1:model.K), ...
    "eta_l", "sigma_l", "T", ...
    "alpha_y", "alpha_ly", "rho"]';

% 2.5. Use the same retained-draw layout and calculations as diagnose_hmc_03.
diagnostic_draws = draws;

%% 3. Set the split length and allocate diagnostics

% 3.1. Use equal early and late halves of each retained chain.
n_half = floor(size(diagnostic_draws,1)/2);

% 3.2. Count the parameter slices in the draws array.
n_parameters = size(diagnostic_draws,3);

% 3.3. Allocate one split R-hat per parameter.
diagnostic_rhat = zeros(n_parameters,1);

% 3.4. Allocate one bulk effective sample size per parameter.
diagnostic_bulk_ess = zeros(n_parameters,1);

% 3.5. Allocate one tail effective sample size per parameter.
diagnostic_tail_ess = zeros(n_parameters,1);

%% 4. Compute split R-hat and effective sample sizes by parameter

% 4.1. Evaluate one parameter or individual effect at a time.
for parameter_index = 1:n_parameters

    % 4.1.1. Split the chains for each parameter: put the first and last
    %        half of every chain in separate columns.
    parameter_draws = [diagnostic_draws(1:n_half,:,parameter_index), ...
        diagnostic_draws(end-n_half+1:end,:,parameter_index)];

    % 4.1.2. Compute ordinary and folded split R-hat: rank the draws
    %        pooled across the split chains, and rank the distances from
    %        the pooled median separately to check agreement in spread.
    rank_inputs = {parameter_draws, ...
        abs(parameter_draws-median(parameter_draws(:)))};

    % Default to infinite R-hat if the within-chain variance is zero.
    rhat_values = Inf(1,2);

    % Compute R-hat for ordinary ranks and for folded ranks.
    for rank_index = 1:2

        % Select the original draws or their distances from the median.
        rank_input = rank_inputs{rank_index};

        % Sort the pooled values and keep their original positions.
        [sorted,index] = sort(rank_input(:));

        % Find the boundaries between groups of tied values.
        breaks = [1; find(diff(sorted)~=0)+1; numel(sorted)+1];

        % Assign each tied group the average of its rank positions.
        group_ranks = (breaks(1:end-1)+breaks(2:end)-1)/2;

        % Allocate ranks in the shape of the split-chain matrix.
        ranks = zeros(size(rank_input));

        % Map the pooled average ranks to their original positions.
        ranks(index) = repelem(group_ranks,diff(breaks));

        % Transform ranks into standard normal scores.
        normalized = -sqrt(2)*erfcinv(2*(ranks-0.375)/(numel(ranks)+0.25));
        if rank_index == 1
            % Save the ordinary rank scores as the input for bulk ESS.
            bulk_ranks = normalized;
        end

        % Compare within-chain variation with variation in chain means.
        % Count the draws in each split chain.
        n = size(normalized,1);

        % Average the sample variances of the split chains.
        within = mean(var(normalized,0,1));
        if within > 0
            % Compare between-chain variation with within-chain variation.
            rhat_values(rank_index) = sqrt((n-1)/n+...
                var(mean(normalized,1),0,2)/within);
        end
    end

    % Use the larger of the ordinary and folded R-hat values.
    diagnostic_rhat(parameter_index) = max(rhat_values);

    % 4.1.3. Compute bulk and tail effective sample sizes: compute bulk ESS
    %        on the normalized ranks, and for tail ESS compute ESS for
    %        indicators at each pooled percentile and take the smaller.
    % Sort the pooled draws to find the tail cutoffs.
    sorted = sort(parameter_draws(:));

    % Convert the requested percentiles to fractional rank positions.
    index = 1+(numel(sorted)-1)*[0.05 0.95];

    % Interpolate the 5th and 95th percentile values.
    bounds = interp1(1:numel(sorted),sorted,index);

    % Use ranks for bulk ESS and indicator sequences for tail ESS.
    ess_inputs = {bulk_ranks, double(parameter_draws<=bounds(1)), ...
        double(parameter_draws>=bounds(2))};

    % Initialize the three ESS estimates at zero.
    ess_values = zeros(1,3);

    % Compute ESS for the bulk and both tails.
    for ess_index = 1:3

        % Use the draw matrix for the selected diagnostic.
        ess_draws = ess_inputs{ess_index};

        % Count the draws per split chain and the number of split chains.
        [n,m] = size(ess_draws);

        % Average the sample variances within split chains.
        within = mean(var(ess_draws,0,1));

        % Combine within-chain variance with the variance of chain means.
        variance = (n-1)/n*within+var(mean(ess_draws,1),0,2);
        if variance <= 0
            % Leave ESS at zero when the input has no estimated variation.
            continue;
        end

        % Estimate autocorrelations by FFT and truncate at the first
        % nonpositive adjacent pair. Enforce monotone pair sums and
        % cap ESS at the number of draws used.
        % Use an FFT of centered, zero-padded draws to obtain lag products.
        spectrum = fft(ess_draws-mean(ess_draws,1),2*n,1);

        % Transform the squared spectrum back to lag autocovariances.
        autocovariance = mean(real(ifft(abs(spectrum).^2,[],1)),2)/n;

        % Convert autocovariances to multi-chain autocorrelation estimates.
        autocorrelations = 1-(within-autocovariance(1:n))/variance;

        % Set the lag-zero correlation to one.
        autocorrelations(1) = 1;

        % Sum consecutive autocorrelations in pairs.
        pairs = sum(reshape(autocorrelations(1:2*floor(n/2)),2,[]),1);

        % Locate the first pair whose sum is zero or negative.
        nonpositive = find(pairs<=0,1);
        if ~isempty(nonpositive)
            % Discard the nonpositive pair and every pair after it.
            pairs = pairs(1:nonpositive-1);
        end

        % Use monotone pair sums and cap ESS at the number of draws.
        ess_values(ess_index) = n*m/max(1,-1+2*sum(cummin(pairs)));
    end

    % Save the bulk ESS from rank-normalized draws.
    diagnostic_bulk_ess(parameter_index) = ess_values(1);

    % Use the smaller ESS of the two tail indicators.
    diagnostic_tail_ess(parameter_index) = min(ess_values(2:3));
end

%% 5. Format and display diagnostics table

% 5.1. Keep the same diagnostic vectors and column labels as the HMC run.
rank_split_rhat = diagnostic_rhat;
bulk_ess = diagnostic_bulk_ess;
tail_ess = diagnostic_tail_ess;
diagnostics = table(parameter_names,rank_split_rhat,bulk_ess,tail_ess, ...
    'VariableNames',{'Parameter','Split_Rhat','Bulk_ESS','Tail_ESS'});

% 5.2. Display one row per population parameter.
disp(diagnostics);

%% 6. Finalize the pipeline stage

% 6.1. Record that diagnostics are ready for BMwGInferenceFour.
bmwg_stage = 3;
