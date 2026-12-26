function [y, utility] = SimulateLogit(x, Beta)
    N = size(x, 1);
    J = length(Beta);
    
    % (1) Simulate values for epsilon (Type I Extreme Value) & utility
    epsilon = -log(-log(rand(N, J)));
    Beta_augmented = [Beta, 0 * Beta];
    utility = x * Beta_augmented + epsilon;
    
    % (2) Simulate the choice for each individual
    [~, choice] = max(utility, [], 2);
    y = (choice == 1);
end