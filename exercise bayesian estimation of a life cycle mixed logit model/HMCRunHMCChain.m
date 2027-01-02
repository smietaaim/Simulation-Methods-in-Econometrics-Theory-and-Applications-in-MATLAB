function [theta_draws,effect_draws,energy_errors,acceptance_rate, ...
    step_size] = HMCRunHMCChain(theta_reference,population_scale,model,...
        prior,n_iteration,burn_in)
%HMCRunHMCChain Generate draws from one joint HMC chain.
%   Draw the initial position and evaluate its potential energy and
%   gradient. At each iteration, draw a new momentum, use leapfrog
%   steps to propose a joint move, and apply the Metropolis acceptance
%   rule using the change in Hamiltonian energy.
%
%   Adapt the step size during the first three quarters of burn-in.
%   Return all population draws, retained individual effects, energy
%   errors, the retained acceptance rate, and the final baseline step size.
%
%   HMCSampleTwo calls this function once per chain. HMCEvalPotentialEnergy is
%   called at initialization and after each leapfrog position update.

%% 1. Draw the initial sampler position

% Position q has 16 scaled population coordinates followed by one
% standardized leisure effect per person. Start each coordinate
% with a standard normal draw. These draws initialize the chain.
% See Neal (2011, ch. 5, Fig. 2) for the position and momentum notation.

% 1.1. Draw standard normal starting values for population and individual coordinates.
position_current = randn(16+model.n,1);

%% 2. Evaluate and check the initial potential energy

% U is minus the joint log posterior in the coordinates used by HMC.
% Both the initial U and its gradient must be finite. Cache them so
% the first leapfrog update can use them directly.

% 2.1. Cache the potential and gradient at the initial position.
[potential_current,grad_potential_current] = ...
    HMCEvalPotentialEnergy(position_current,theta_reference,population_scale,...
        model,prior);

% 2.2. Reject a nonfinite starting state before sampling.
assert(isfinite(potential_current) && ...
    all(isfinite(grad_potential_current)),'Invalid starting state.');

%% 3. Allocate space for draws and transition diagnostics

% Store all population draws and one energy error and acceptance
% indicator per transition, including burn-in. Reserve space for
% individual effects only for the retained iterations.

% 3.1. Allocate all population draws, including burn-in.
theta_draws = zeros(n_iteration,16);

% 3.2. Allocate individual effects for retained transitions only.
effect_draws = zeros(n_iteration-burn_in,model.n);

% 3.3. Allocate one Hamiltonian error per trajectory.
energy_errors = zeros(n_iteration,1);

% 3.4. Mark proposals as rejected until accepted.
accepted = false(n_iteration,1);

%% 4. Set the acceptance target and trajectory controls

% The target of 0.82 guides step-size adaptation. The minimum
% and maximum bound the baseline step size during adaptation.
% Each proposal uses an integer leapfrog count between 28 and 56.

% 4.1. Set the target for step-size adaptation.
target_acceptance = 0.82;

% 4.2. Set the lower bound for the adapted step size.
min_step_size = 0.0005;

% 4.3. Set the upper bound for the adapted step size.
max_step_size = 0.18;

% 4.4. Set the range for random leapfrog trajectory lengths.
leapfrog_step_range = [28 56];

%% 5. Initialize the warm-up adaptation

% Start with a baseline step size of 0.04. Track its running average
% on the log scale, a log reference value, and the smoothed gap
% between target and actual acceptance probabilities. The bounded
% dual-averaging update runs during the first three quarters of burn-in
% (Hoffman and Gelman, 2014).

% 5.1. Start adaptation from this baseline step size.
step_size = 0.04;

% 5.2. Initialize the running average on the log scale.
averaged_log_step_size = log(step_size);

% 5.3. Set the center of the adaptation formula.
log_step_reference = log(10*step_size);

% 5.4. Initialize the smoothed gap from the acceptance target.
mean_acceptance_error = 0;

% 5.5. Adapt during the first three quarters of burn-in.
num_adaptation_steps = floor(3*burn_in/4);

%% 6. Run the HMC sampling loop

% 6.1. Iterate over HMC transitions.
for iteration = 1:n_iteration

    % 6.1.1. Draw a new momentum and copy the current state.
    % At each transition, refresh momentum from a standard multivariate
    % normal. This corresponds to the identity mass matrix and gives
    % kinetic energy K(p) = p'*p/2. Keep the current position and its
    % cached quantities available in case the proposal is rejected.
    momentum_current = randn(size(position_current));
    position_proposed = position_current;
    momentum_proposed = momentum_current;

    % 6.1.2. Randomize the trajectory controls.
    % Multiply the baseline step size by a factor between 0.9 and 1.1.
    % Also draw the number of leapfrog steps from the fixed integer
    % range. Hold both values fixed within this trajectory. Multiplying
    % them gives the total simulated trajectory time. See MathWorks
    % hmcSampler, JitterMethod, for a related implementation.
    trajectory_step_size = step_size*(0.9+0.2*rand);
    n_leapfrog_steps = randi(leapfrog_step_range);

    % 6.1.3. Take the first half step in momentum.
    % Start leapfrog by subtracting half a step times the gradient of U.
    % The minus sign comes from the force in Hamilton's equations:
    % momentum changes in the direction of minus the potential gradient.
    momentum_proposed = momentum_proposed - ...
        (trajectory_step_size/2)*grad_potential_current;
    valid_proposal = true;

    % 6.1.4. Integrate along the leapfrog trajectory.
    for leapfrog_step = 1:n_leapfrog_steps

        % Take a full position step and evaluate the new point.
        % With an identity mass matrix, momentum is also the position
        % velocity. Move the position by step size times momentum. Evaluate
        % the potential and gradient at the proposed point for the next
        % update.
        position_proposed = position_proposed + ...
            trajectory_step_size*momentum_proposed;
        [potential_proposed,grad_potential_proposed] = ...
            HMCEvalPotentialEnergy(position_proposed,theta_reference, ...
                population_scale,model,prior);

        % Stop a trajectory if its potential or gradient is nonfinite.
        % Mark the proposal invalid and exit the leapfrog loop. The
        % Metropolis correction below then assigns acceptance probability
        % zero.
        if ~isfinite(potential_proposed) || ...
            any(~isfinite(grad_potential_proposed))
            valid_proposal = false;
            break;
        end

        % Take full momentum steps between the endpoints.
        % Use the new gradient for the full momentum update between
        % successive position steps. The endpoint update after the loop
        % uses a half step. A full interior step combines two adjacent half
        % steps.
        if leapfrog_step < n_leapfrog_steps
            momentum_proposed = momentum_proposed - ...
                trajectory_step_size*grad_potential_proposed;
        end
    end

    % 6.1.5. Finish the trajectory and compare Hamiltonian energies.
    % Start with infinite energy error for an invalid trajectory. For
    % a valid trajectory, take the final half momentum step and flip
    % the momentum. The flip pairs the proposal with its reverse and
    % leaves kinetic energy unchanged because K is quadratic.
    %
    % The energy error is proposed H minus current H, with H = U + K.
    % A positive error means the numerical trajectory increased H.
    energy_error = Inf;
    if valid_proposal
        momentum_proposed = -(momentum_proposed - ...
            (trajectory_step_size/2)*grad_potential_proposed);
        kinetic_current = (momentum_current.'*momentum_current)/2;
        kinetic_proposed = (momentum_proposed.'*momentum_proposed)/2;
        energy_error = (potential_proposed-potential_current)+...
            (kinetic_proposed-kinetic_current);
    end

    % 6.1.6. Calculate the Metropolis acceptance probability.
    % Record the energy error and set log acceptance to
    % min(0,-energy_error) for a finite error. An increase of log(2) in H
    % gives acceptance probability 1/2. A finite decrease gives probability
    % one. Record the error even for rejected proposals.
    energy_errors(iteration) = energy_error;
    log_acceptance = -Inf;
    if isfinite(energy_error)
        log_acceptance = min(0,-energy_error);
    end

    % 6.1.7. Accept the proposal or retain the current state.
    % Compare the log of a uniform draw with the log acceptance
    % probability. On acceptance, store the proposed position together
    % with its potential and gradient. On rejection, keep the current
    % position and its cached values for the next transition.
    if log(rand) < log_acceptance
        position_current = position_proposed;
        potential_current = potential_proposed;
        grad_potential_current = grad_potential_proposed;
        accepted(iteration) = true;
    end

    % 6.1.8. Update the smoothed acceptance error and step size during warm-up.
    % Use exp(log_acceptance), the proposal's acceptance probability,
    % to update the average difference from the target. An acceptance
    % probability below target contributes a positive error, which tends
    % to decrease the next baseline step size.
    if iteration <= num_adaptation_steps
        mean_acceptance_error = mean_acceptance_error+...
            (target_acceptance-exp(log_acceptance)-...
                mean_acceptance_error)/(iteration+10);

        % Compute and smooth the next baseline step size on the log scale.
        proposed_log_step_size = min(log(max_step_size),...
            max(log(min_step_size),log_step_reference-sqrt(iteration)/...
                0.05*mean_acceptance_error));
        averaged_log_step_size = averaged_log_step_size+...
            iteration^(-0.75)*(proposed_log_step_size-...
                averaged_log_step_size);

        % Freeze the averaged baseline when adaptation ends.
        if iteration == num_adaptation_steps
            step_size = exp(averaged_log_step_size);
        else
            step_size = exp(proposed_log_step_size);
        end
    end

    % 6.1.9. Map the current population draw back to model units.
    % Store the chain's position after the accept or reject decision.
    % First undo the population scaling. Exponentiate entries 12, 13
    % and 16 to recover sigma_l, T - maxHours and rho. Then add
    % maxHours to entry 13 to recover T.
    theta = theta_reference+population_scale*position_current(1:16);
    theta([12 13 16]) = exp(theta([12 13 16]));
    theta(13) = theta(13)+model.maxHours;
    theta_draws(iteration,:) = theta.';

    % 6.1.10. Store the individual effects after burn-in.
    % Convert each standardized coordinate z_i to its leisure effect
    % by multiplying by the current draw of sigma_l. Subtract burn_in
    % from the iteration number so the first retained draw occupies
    % the first row of effect_draws.
    if iteration > burn_in
        effect_draws(iteration-burn_in,:) = ...
            theta(12)*position_current(17:end).';
    end
end

%% 7. Report the fraction of retained transitions accepted

% Average the acceptance indicators after burn-in. Rejections are
% valid chain transitions and leave a repeated position in the
% draws. The acceptance rate measures how often proposals are
% accepted. Mixing also depends on how far those proposals move.

% 7.1. Compute the mean post-burn-in acceptance rate.
acceptance_rate = mean(accepted(burn_in+1:end));

end
