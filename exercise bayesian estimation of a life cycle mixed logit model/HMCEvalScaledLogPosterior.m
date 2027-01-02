function [log_posterior,gradient] = HMCEvalScaledLogPosterior(position,...
    theta_reference,population_scale,model,prior)
%HMCEvalScaledLogPosterior Evaluate the log posterior in HMC coordinates.
%   Map the scaled population coordinates to the transformed model
%   parameters and pass them with the standardized individual effects
%   to HMCEvalJointLogPosterior. Use the chain rule to express the gradient
%   in the coordinates used by the sampler.
%
%   HMCSetupOne uses this function to check the gradient.
%   HMCEvalPotentialEnergy calls it during sampling.

%% 1. Map the population parameters from sampler coordinates

% The first 16 entries q are the scaled population coordinates, and entries
% 17 through the end are the standardized individual coordinates z_i.
% Adding population_scale * q to theta_reference locates the transformed
% population parameters (with log(sigma_l), log(T - maxHours), and log(rho)
% in entries 12, 13, and 16).

% 1.1. Apply the fixed 16-by-16 population scaling map to q = position(1:16).
theta_transformed = theta_reference+population_scale*position(1:16);

%% 2. Extract the standardized individual leisure effects

% 2.1. Extract z_i = position(17:end) so HMCEvalJointLogPosterior can form
%      sigma_l * z_i and evaluate the standard normal prior and derivatives.
z_i = position(17:end);

%% 3. Evaluate the joint log posterior and the model gradient

% 3.1. Evaluate the target density and gradient with respect to
%      theta_transformed and z_i.
[log_posterior,gradient] = HMCEvalJointLogPosterior(theta_transformed,z_i,...
    model,prior);

%% 4. Transform the population gradient via the chain rule

% The affine scaling map has constant Jacobian determinant, which cancels in
% the acceptance ratio and has zero derivative with respect to position.
% Multiplying gradient(1:16) by population_scale.' applies the chain rule
% across all 16 scaled population coordinates while leaving z_i derivatives
% unchanged.

% 4.1. Replace the first 16 gradient entries with derivatives in q.
gradient(1:16) = population_scale.'*gradient(1:16);

end
