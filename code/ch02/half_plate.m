function Tc = half_plate(with_block, L, k, rho, c_p, k_cu, rho_cu, c_cu, L_cu, T_i, T_s, t_end)
% HALF_PLATE  Backward Euler finite volumes on half of the glass plate of
%   Worked Problem 2.8 (symmetry at the centre), with or without a copper
%   block of thickness L_cu whose back face is held at T_s. Returns the
%   temperature of the cell next to the centre at t_end.
n_g = 100; n_cu = 60; dt = 0.01;
dxg = L / 2 / n_g;
kk = k * ones(n_g, 1); dd = dxg * ones(n_g, 1); cc = rho * c_p * dxg * ones(n_g, 1);
T = T_i * ones(n_g, 1);
if with_block
    dxc = L_cu / n_cu;
    kk = [kk; k_cu * ones(n_cu, 1)]; dd = [dd; dxc * ones(n_cu, 1)];
    cc = [cc; rho_cu * c_cu * dxc * ones(n_cu, 1)]; T = [T; T_s * ones(n_cu, 1)];
end
n = numel(kk);
g = 1 ./ (dd(1:end-1) ./ (2 * kk(1:end-1)) + dd(2:end) ./ (2 * kk(2:end)));
g_end = 2 * kk(end) / dd(end);
A = diag(g, 1) + diag(g, -1) - diag([g; 0] + [0; g]);
A(end, end) = A(end, end) - g_end;
b = zeros(n, 1); b(end) = g_end * T_s;
Minv = inv(diag(cc / dt) - A);
for s = 1:round(t_end / dt)
    T = Minv * (cc / dt .* T + b);
end
Tc = T(1);
end
