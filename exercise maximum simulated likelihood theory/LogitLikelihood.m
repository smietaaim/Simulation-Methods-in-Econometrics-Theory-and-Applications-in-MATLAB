function [LL, ll_i] = LogitLikelihood(Beta, y, x)
    Lambda_xb = exp(x * Beta) ./ (1 + exp(x * Beta));
    ll_i = y .* log(Lambda_xb) + (1 - y) .* log(1 - Lambda_xb);
    LL = -sum(ll_i);
end