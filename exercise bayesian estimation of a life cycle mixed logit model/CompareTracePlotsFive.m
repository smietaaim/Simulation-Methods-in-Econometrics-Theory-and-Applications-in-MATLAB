%CompareTracePlotsFive Plot and export MCMC trace plots across all samplers.
%   Run this script after MwGInferenceFour, BMwGInferenceFour, and
%   HMCInferenceFour have saved their respective MAT-files. It loads the
%   full chain histories (including burn-in) for all three samplers and
%   exports a four-page PDF comparing all 16 population parameters.

%% 1. Configure sampler paths and display labels

% 1.1. Resolve the parent folder containing this script.
root_folder = fileparts(mfilename('fullpath'));

% 1.2. Define the relative paths to the three saved result files.
%      Update the subfolder names below if your folders differ.
result_files = { ...
    fullfile(root_folder,'MwG','MwGResults.mat'), ...
    fullfile(root_folder,'BMwG','BMwGResults.mat'), ...
    fullfile(root_folder,'HMC','HMCResults.mat')};

% 1.3. Define the column titles and parameter display labels.
sampler_titles = { ...
    'Joint Metropolis-within-Gibbs', ...
    'Four-Block Metropolis-within-Gibbs', ...
    'Joint Hamiltonian Monte Carlo'};

parameter_labels = { ...
    '\beta_{l,1}', '\beta_{l,2}', '\beta_{l,3}', '\beta_{l,4}', ...
    '\beta_{l,5}', '\beta_{l,6}', '\beta_{l,7}', '\beta_{l,8}', ...
    '\beta_{l,9}', '\beta_{l,10}', '\eta_l', '\sigma_l', ...
    'T', '\alpha_y', '\alpha_{ly}', '\rho'};

% 1.4. Define four distinct chain colors and the output PDF path.
chain_colors = [ ...
    0.0000 0.4470 0.7410; ...
    0.8500 0.3250 0.0980; ...
    0.9290 0.6940 0.1250; ...
    0.4940 0.1840 0.5560];

timestamp = char(datetime('now','Format','yyyyMMdd_HHmmss'));
pdf_path = fullfile(root_folder,sprintf('mcmc_trace_plots_%s.pdf',timestamp));

%% 2. Load and validate draws from all three samplers

% 2.1. Verify that all three result files exist on disk.
n_samplers = numel(result_files);
for s = 1:n_samplers
    assert(isfile(result_files{s}), ...
        'Missing result file: %s',result_files{s});
end

% 2.2. Extract full draws [n_iteration x n_chains x 16] and burn-in counts.
all_draws = cell(n_samplers,1);
burn_ins = zeros(n_samplers,1);

for s = 1:n_samplers
    loaded = load(result_files{s});
    burn_ins(s) = loaded.burn_in;

    if isfield(loaded,'theta_draws')
        % HMC stores full draws directly as [n_iteration x n_chains x 16].
        all_draws{s} = loaded.theta_draws;
    elseif isfield(loaded,'chain_results')
        % MwG and BMwG store full draws per chain in chain_results{c}.theta_draws.
        n_chains = numel(loaded.chain_results);
        n_iter = loaded.n_iteration;
        n_params = size(loaded.chain_results{1}.theta_draws,2);
        sampler_draws = zeros(n_iter,n_chains,n_params);

        for c = 1:n_chains
            sampler_draws(:,c,:) = reshape( ...
                loaded.chain_results{c}.theta_draws,n_iter,1,n_params);
        end
        all_draws{s} = sampler_draws;
    else
        error('Unrecognized draw layout in %s.',result_files{s});
    end
end

%% 3. Generate trace plots across four pages (four parameters per page)

% 3.1. Configure page pagination (4 parameters x 3 samplers per page).
n_parameters = numel(parameter_labels);
params_per_page = 4;
n_pages = ceil(n_parameters/params_per_page);

% 3.2. Loop over pages, parameters, and samplers to draw and export figures.
for page = 1:n_pages

    % Determine the parameter indices shown on the current page.
    first_param = (page - 1)*params_per_page + 1;
    last_param = min(page*params_per_page,n_parameters);
    page_params = first_param:last_param;
    n_rows = numel(page_params);

    % Create an invisible landscape figure sized for PDF export.
    fig = figure('Visible','off','Units','inches', ...
        'Position',[0.5 0.5 11 8.5],'Color','w');
    tl = tiledlayout(fig,n_rows,n_samplers, ...
        'TileSpacing','compact','Padding','compact');

    for r = 1:n_rows
        p = page_params(r);

        for s = 1:n_samplers
            ax = nexttile(tl,(r - 1)*n_samplers + s);
            hold(ax,'on');

            draws_sp = all_draws{s}(:,:,p);
            [n_iter,n_chains] = size(draws_sp);

            % Plot each chain's trajectory across all iterations.
            for c = 1:n_chains
                plot(ax,1:n_iter,draws_sp(:,c), ...
                    'Color',chain_colors(c,:),'LineWidth',0.6);
            end

            % Mark the end of burn-in with a vertical dashed line.
            if burn_ins(s) > 0 && burn_ins(s) < n_iter
                xline(ax,burn_ins(s),'--k','LineWidth',0.9);
            end

            hold(ax,'off');
            xlim(ax,[1 n_iter]);
            box(ax,'on');
            set(ax,'FontSize',8);

            % Add sampler column headers on the top row.
            if r == 1
                title(ax,sampler_titles{s},'FontSize',9,'FontWeight','bold');
            end

            % Add parameter labels on the left column.
            if s == 1
                ylabel(ax,parameter_labels{p},'FontSize',9,'Interpreter','tex');
            end

            % Add iteration labels on the bottom row.
            if r == n_rows
                xlabel(ax,'Iteration','FontSize',8);
            end
        end
    end

    % Append the current page to the multi-page PDF.
    exportgraphics(fig,pdf_path,'ContentType','vector','Append',page > 1);
    close(fig);
end

%% 4. Report completion

% 4.1. Display the path to the exported multi-page trace plot PDF.
fprintf('Saved combined trace plots to %s\n',pdf_path);
