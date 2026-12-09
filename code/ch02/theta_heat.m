function T = theta_heat(theta, dt, nst, D, dx, K, T_i, T_s, N)
% THETA_HEAT  theta-scheme for the 1D heat equation with fixed face temperatures
%   (Worked Problem 2.8). theta = 1: backward Euler; theta = 1/2: Crank-Nicolson.
%   K is the sparse second-difference matrix of the N - 1 interior nodes.
r = D * dt / dx^2;
n = N - 1;
Aimp = speye(n) - theta * r * K;
T = T_i * ones(N + 1, 1); T([1, end]) = T_s;
for s = 1:nst
    rhs = T(2:end-1) + (1 - theta) * r * (T(3:end) - 2 * T(2:end-1) + T(1:end-2));
    rhs(1) = rhs(1) + theta * r * T_s; rhs(end) = rhs(end) + theta * r * T_s;
    T(2:end-1) = Aimp \ rhs;
end
end
