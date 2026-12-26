function LL = LogitSimulatedLikelihood(Beta,y,x,neg_mu_sorted)
    % neg_mu_sorted is R x N, sorted in an ascending order in each column
    [R,N] = size(neg_mu_sorted);
    % Compute 1 x N threshold vector (x_i * Beta)
    xb_row = single(x * Beta)';
    % Vectorized binary search across all N individuals simultaneously
    % Finds count of draws in each column where -mu_{i,r} <= x_i * Beta
    low  = zeros(1, N);
    high = repmat(R + 1, 1, N);
    col_offset = (0:N-1) * R;
    for step = 1:ceil(log2(R + 1))
        mid = max(1, floor((low + high) * 0.5));
        mask = neg_mu_sorted(col_offset + mid) <= xb_row;
        low(mask) = mid(mask);
        high(~mask) = mid(~mask);
    end
    % Simulated probability (N x 1)
    SimProb = (low / R)';
    SimProb = max(min(SimProb, 1 - 1e-6), 1e-6);
    % Negative simulated log-likelihood
    LL = -sum(y .* log(SimProb) + (1 - y) .* log(1 - SimProb));
end