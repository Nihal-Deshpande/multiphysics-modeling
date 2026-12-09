function dn = bvp_direct(W, L, D, S, N, dn0)
% BVP_DIRECT  Grid solution of dn'' = dn/L^2, dn(0) = dn0, -D dn'(W) = S dn(W).
h = W / N; A = zeros(N + 1); b = zeros(N + 1, 1);
A(1, 1) = 1; b(1) = dn0;
for i = 2:N
    A(i, i-1:i+1) = [1, -2 - (h / L)^2, 1];
end
if isinf(S)
    A(N + 1, N + 1) = 1;
else
    A(N + 1, N:N+1) = [2, -2 - (h / L)^2 - 2 * h * S / D];
end
dn = A \ b;
end
