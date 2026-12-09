% Worked Problem 3.7 -- A boundary value problem: excess carriers between a junction and a back surface.
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'common'));
% BEGIN given
mu_n = 1400e-4; V_T = 0.025852; tau_n = 10e-6; W = 300e-6; dn0 = 1; N = 60;
N_A = 1.0e21; n_i = 9.65e15; V_j = 0.50; S_metal = 1.0e4;
% END given
% BEGIN solve
D = mu_n * V_T; L = sqrt(D * tau_n); w = W / L;
S_list = [0, 1, D / L, 100, Inf];
e1 = max(abs(bvp_direct(W, L, D, 10, N, dn0) - bvp_exact(linspace(0, W, N + 1)', W, L, D, 10, dn0)));
e2 = max(abs(bvp_direct(W, L, D, 10, 2 * N, dn0) - bvp_exact(linspace(0, W, 2 * N + 1)', W, L, D, 10, dn0)));
o = odeset('RelTol', 1e-12, 'AbsTol', 1e-14);
f = @(x, y) [y(2); y(1) / L^2];
[~, y0] = ode45(f, [0, W], [dn0; 0], o); [~, y1] = ode45(f, [0, W], [dn0; 1 / L], o);
g0 = D * y0(end, 2) + 10 * y0(end, 1); g1 = D * y1(end, 2) + 10 * y1(end, 1);
a = g0 / (g0 - g1); endsh = (1 - a) * y0(end, 1) + a * y1(end, 1);
err_shoot = abs(endsh - bvp_exact(W, W, L, D, 10, dn0)) / bvp_exact(W, W, L, D, 10, dn0);
W20 = 20 * L;
err20 = max(abs(bvp_direct(W20, L, D, 0, 800, dn0) - bvp_exact(linspace(0, W20, 801)', W20, L, D, 0, dn0)));
[~, y0] = ode45(f, [0, W20], [dn0; 0], o); [~, y1] = ode45(f, [0, W20], [dn0; 1 / L], o);
a = y0(end, 2) / (y0(end, 2) - y1(end, 2)); sh20 = (1 - a) * y0(end, 1) + a * y1(end, 1);
err_shoot20 = abs(sh20 / bvp_exact(W20, W20, L, D, 0, dn0) - 1);
ks = [10, 15, 20]; meas = zeros(1, 3);
for j = 1:3
    Wk = ks(j) * L;
    [~, y0] = ode45(f, [0, Wk], [dn0; 0], o); [~, y1] = ode45(f, [0, Wk], [dn0; 1 / L], o);
    a = y0(end, 2) / (y0(end, 2) - y1(end, 2)); ek = (1 - a) * y0(end, 1) + a * y1(end, 1);
    meas(j) = abs(ek * cosh(ks(j)) / dn0 - 1);
end
n_p0 = n_i^2 / N_A; dn0_phys = n_p0 * expm1(V_j / V_T); s_metal = S_metal * L / D;
% END solve
book_put('ch03.bvp.D', D);
book_put('ch03.bvp.taun', tau_n);
book_put('ch03.bvp.L', L);
book_put('ch03.bvp.W', W);
book_put('ch03.bvp.w', w);
book_put('ch03.bvp.N', N);
book_put('ch03.bvp.Sspecial', D / L);
keys = {'zero', 'one', 'special', 'hundred', 'ohmic'};
for j = 1:5
    S = S_list(j);
    if isinf(S), r = coth(w); else, s = S * L / D; r = (sinh(w) + s * cosh(w)) / (cosh(w) + s * sinh(w)); end
    book_put(['ch03.bvp.ratio', keys{j}], r);
    book_put(['ch03.bvp.end', keys{j}], bvp_exact(W, W, L, D, S, dn0));
end
book_put('ch03.bvp.errfd', e1);
book_put('ch03.bvp.pfd', log2(e1 / e2));
book_put('ch03.bvp.errshoot', err_shoot);
for k = [5, 10, 15, 20]
    book_put(sprintf('ch03.bvp.amp%d', k), sinh(k)^2);
    book_put(sprintf('ch03.bvp.shooterr%d', k), eps * sinh(k)^2);
end
book_put('ch03.bvp.errtwenty', err20);
book_put('ch03.bvp.NA', N_A);
book_put('ch03.bvp.Vj', V_j);
book_put('ch03.bvp.np0', n_p0);
book_put('ch03.bvp.dn0', dn0_phys);
book_put('ch03.bvp.inj', dn0_phys / N_A);
book_put('ch03.bvp.Smetal', S_metal);
book_put('ch03.bvp.smetal', s_metal);
book_put('ch03.bvp.Skin', sqrt(8 * 1.380649e-23 * 300 / (pi * 0.26 * 9.1093837139e-31)) / 4);
book_put('ch03.bvp.fluxchg', (coth(w) / tanh(w) - 1) * 100);
book_check(err_shoot20 > 1 && abs(log2(e1 / e2) - 2) < 0.05 && err_shoot < 1e-8, 'ch03_wp7_diffusion: err_shoot20 > 1 && abs(log2(e1 / e2) - 2) < 0.05 && err_shoot < 1e-8');
book_check(meas(1) < 1e-6 && meas(3) > 1e-2 && all(abs(log10(meas(1:2) ./ (eps * sinh(ks(1:2)).^2))) < 1.5), 'ch03_wp7_diffusion: meas(1) < 1e-6 && meas(3) > 1e-2 && shooting errors within a factor 30 of eps sinh^2(k)');
