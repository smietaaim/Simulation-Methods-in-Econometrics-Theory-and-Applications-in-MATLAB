%HMCDiagnosticsThree Compute convergence diagnostics for the HMC chains.
%   Run this script after HMCSampleTwo in the same workspace.
%   It computes rank-normalized split R-hat, bulk ESS, and tail ESS
%   for population parameters and individual effects. Then run
%   HMCInferenceFour to report and save the results.

%% 1. Verify prerequisites and reset the pipeline stage

% 1.1. Check that the chains are available.
assert(exist('hmc_stage','var') == 1 && hmc_stage >= 2, ...
    'Run HMCSampleTwo.m first in this workspace.');

% 1.2. Mark any previous diagnostics as out of date.
hmc_stage = 2;

%% 2. Prepare retained draws

% 2.1. Discard population burn-in. The individual effects are already retained.
retained_draws = theta_draws(burn_in+1:end,:,:);

%% 3. Compute convergence diagnostics for population parameters and effects

% 3.1. Apply the same diagnostics first to population draws, then to effects.
for diagnostic_group = 1:2

    % Select population draws or individual-effect draws.
    if diagnostic_group == 1
        diagnostic_draws = retained_draws;
    else
        diagnostic_draws = effect_draws;
    end

    % 3.1.1. Set the split length and allocate diagnostics.
    % Use equal early and late halves of each retained chain.
    n_half = floor(size(diagnostic_draws,1)/2);

    % Count the parameter slices in the draws array.
    n_parameters = size(diagnostic_draws,3);

    % Allocate one split R-hat per parameter.
    diagnostic_rhat = zeros(n_parameters,1);

    % Allocate one bulk effective sample size per parameter.
    diagnostic_bulk_ess = zeros(n_parameters,1);

    % Allocate one tail effective sample size per parameter.
    diagnostic_tail_ess = zeros(n_parameters,1);

    % Evaluate one parameter or individual effect at a time.
    for parameter_index = 1:n_parameters

        % 3.1.2. Split the chains for each parameter: put the first and last
        %        half of every chain in separate columns.
        parameter_draws = [diagnostic_draws(1:n_half,:,parameter_index), ...
            diagnostic_draws(end-n_half+1:end,:,parameter_index)];

        % 3.1.3. Compute ordinary and folded split R-hat: rank the draws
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

        % 3.1.4. Compute bulk and tail effective sample sizes: compute bulk ESS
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

    % Keep the two sets of diagnostic outputs in separate variables.
    if diagnostic_group == 1
        rank_split_rhat = diagnostic_rhat;
        bulk_ess = diagnostic_bulk_ess;
        tail_ess = diagnostic_tail_ess;
    else
        effect_rhat = diagnostic_rhat;
        effect_bulk_ess = diagnostic_bulk_ess;
        effect_tail_ess = diagnostic_tail_ess;
    end
end

%% 4. Clean up temporary variables and finalize the pipeline stage

% 4.1. Release the temporary diagnostic input.
clear diagnostic_draws

% 4.2. Record that diagnostics are ready for reporting.
hmc_stage = 3;
