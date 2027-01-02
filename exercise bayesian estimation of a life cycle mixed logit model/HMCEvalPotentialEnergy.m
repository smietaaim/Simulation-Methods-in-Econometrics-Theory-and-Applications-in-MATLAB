function [U,grad_U] = HMCEvalPotentialEnergy(position,theta_reference,...
    population_scale,model,prior)
%HMCEvalPotentialEnergy Evaluate the potential energy and its gradient.
%   Call HMCEvalScaledLogPosterior at the supplied position. Take the
%   negative of the log posterior and its gradient to obtain the
%   potential energy and the gradient used by leapfrog.
%
%   HMCRunHMCChain calls this function at the initial position and
%   after each leapfrog position update.

%% 1. Evaluate the scaled log posterior and gradient

% 1.1. Map the population block to model coordinates and compute its gradient
%      in sampler coordinates (matching the order and size of position).
[log_posterior,gradient] = HMCEvalScaledLogPosterior(position,...
    theta_reference,population_scale,model,prior);

%% 2. Convert the log posterior into potential energy

% 2.1. Set U = -log(posterior density) up to an additive constant so that
%      total Hamiltonian energy is H = U + K.
U = -log_posterior;

%% 3. Compute the potential energy gradient

% 3.1. Differentiate U to obtain grad_U = -gradient for half and full
%      leapfrog momentum steps.
grad_U = -gradient;

end
