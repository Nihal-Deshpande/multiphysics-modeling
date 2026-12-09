% Worked Problem 2.8 -- The heat equation in time: FTCS, backward Euler and Crank-Nicolson.
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'common'));
% BEGIN given
L = 20e-3; k = 1.4; rho = 2225; c_p = 835;
T_i = 20; T_s = 80; t_end = 120; N = 200;
% END given
% BEGIN solve
D = k / (rho * c_p);
dx = L / N;
m_ = 0:199; a_ = (2 * m_ + 1) * pi;
exact_at = @(xx, t) T_s + (T_i - T_s) * sum(4 * (-1).^m_ ./ a_ .* cos(a_ * (xx - L/2) / L) ...
                                            .* exp(-a_.^2 * D * t / L^2));
ic = N / 2 + 1;
Tc_exact = exact_at(L / 2, t_end);
% explicit FTCS
r_ok = 0.4;
dt_ok = r_ok * dx^2 / D;
n_ok = round(t_end / dt_ok);
dt_ok = t_end / n_ok;
T = T_i * ones(N + 1, 1); T([1, end]) = T_s; r = D * dt_ok / dx^2;
for s = 1:n_ok
    T(2:end-1) = T(2:end-1) + r * (T(3:end) - 2 * T(2:end-1) + T(1:end-2));
end
err_ftcs = abs(T(ic) - Tc_exact);
T = T_i * ones(N + 1, 1); T([1, end]) = T_s;
for s = 1:100
    T(2:end-1) = T(2:end-1) + 0.6 * (T(3:end) - 2 * T(2:end-1) + T(1:end-2));
end
blow = max(abs(T - T_s));
% theta schemes with a sparse tridiagonal solve
n = N - 1; e = ones(n, 1);
K = spdiags([e, -2 * e, e], -1:1, n, n);
theta_run = @(theta, dt, nst) theta_heat(theta, dt, nst, D, dx, K, T_i, T_s, N);
Tref = theta_run(0.5, 1/16, round(t_end * 16));
T_ref = Tref(ic);
err_grid = abs(T_ref - Tc_exact);
dts = [8, 4, 2, 1];
err_be = zeros(1, 4); err_cn = zeros(1, 4);
for j = 1:4
    Tb = theta_run(1.0, dts(j), round(t_end / dts(j))); err_be(j) = abs(Tb(ic) - T_ref);
    Tn = theta_run(0.5, dts(j), round(t_end / dts(j))); err_cn(j) = abs(Tn(ic) - T_ref);
end
p_be = log2(err_be(end-1) / err_be(end));
p_cn = log2(err_cn(end-1) / err_cn(end));
r_big = D * 30 / dx^2;
T_cn30 = theta_run(0.5, 30, 4);
T_be30 = theta_run(1.0, 30, 4);
T_face_exact = exact_at(dx, t_end);
% END solve
% BEGIN sensitivity
centre_with = @(kk, cc) T_s + (T_i - T_s) * sum(4 * (-1).^m_ ./ a_ ...
                        .* exp(-a_.^2 * (kk / (rho * cc)) * t_end / L^2));
dk = 1e-3 * k; dc = 1e-3 * c_p;
c_k = (centre_with(k + dk, c_p) - centre_with(k - dk, c_p)) / (2 * dk);
c_c = (centre_with(k, c_p + dc) - centre_with(k, c_p - dc)) / (2 * dc);
a_k = 0.10 * k; a_c = 0.05 * c_p;          % bounds: +-10 % on k, +-5 % on c_p
u_Tc = sqrt((c_k * a_k / sqrt(3))^2 + (c_c * a_c / sqrt(3))^2);
k_cu = 401; rho_cu = 8933; c_cu = 385;     % pure copper, 300 K (Appendix B)
e_g = sqrt(k * rho * c_p); e_cu = sqrt(k_cu * rho_cu * c_cu);
T_contact = (e_cu * T_s + e_g * T_i) / (e_cu + e_g);
L_cu = 30e-3;
dTc_block = half_plate(true, L, k, rho, c_p, k_cu, rho_cu, c_cu, L_cu, T_i, T_s, t_end) ...
          - half_plate(false, L, k, rho, c_p, k_cu, rho_cu, c_cu, L_cu, T_i, T_s, t_end);
N_r = 50; Bi_d = 1.0;                      % FTCS with a convective end
Mf = diag(-2 * ones(N_r, 1)) + diag(ones(N_r - 1, 1), 1) + diag(ones(N_r - 1, 1), -1);
Mf(end, end - 1) = 2; Mf(end, end) = -2 - 2 * Bi_d;
Fo_eig = 2 / max(abs(eig(Mf)));
Fo_pos = 1 / (2 * (1 + Bi_d));
% END sensitivity
book_put('ch02.heat.L', L);
book_put('ch02.heat.D', D);
book_put('ch02.heat.Ti', T_i);
book_put('ch02.heat.Ts', T_s);
book_put('ch02.heat.tend', t_end);
book_put('ch02.heat.N', N);
book_put('ch02.heat.dx', dx);
book_put('ch02.heat.Tc', Tc_exact);
book_put('ch02.heat.Tcfine', Tc_exact);
book_put('ch02.heat.dtok', dt_ok);
book_put('ch02.heat.nok', n_ok);
book_put('ch02.heat.errftcs', err_ftcs);
book_put('ch02.heat.blow', blow);
for j = 1:4
    book_put(sprintf('ch02.heat.be%d', dts(j)), err_be(j));
    book_put(sprintf('ch02.heat.cn%d', dts(j)), err_cn(j));
end
book_put('ch02.heat.pbe', p_be);
book_put('ch02.heat.pcn', p_cn);
book_put('ch02.heat.tauone', L^2 / (pi^2 * D));
book_put('ch02.heat.zigzag', abs(1 - 4 * 0.6));
book_put('ch02.heat.rok', r_ok);
book_put('ch02.heat.rbad', 0.6);
% a hot-water bath is not a Dirichlet face: Biot number h (L/2) / k for water
h_lo = 300; h_hi = 3000;                       % W/(m^2 K), still to agitated water
book_put('ch02.heat.hlo', h_lo);
book_put('ch02.heat.hhi', h_hi);
book_put('ch02.heat.Bilo', h_lo * L / 2 / k);
book_put('ch02.heat.Bihi', h_hi * L / 2 / k);
book_put('ch02.heat.dtbig', 30);
book_put('ch02.heat.rbig', r_big);
book_put('ch02.heat.errgrid', err_grid);
book_put('ch02.heat.faceexact', T_face_exact);
book_put('ch02.heat.facecn', T_cn30(2));
book_put('ch02.heat.facebe', T_be30(2));
book_put('ch02.heat.becentre30', T_be30(ic));
book_put('ch02.heat.cncentre30', T_cn30(ic));
book_put('ch02.heat.ck', c_k);
book_put('ch02.heat.dTk', c_k * a_k);
book_put('ch02.heat.dTc', c_c * a_c);
book_put('ch02.heat.uTc', u_Tc);
book_put('ch02.heat.effratio', e_cu / e_g);
book_put('ch02.heat.Tcontact', T_contact);
book_put('ch02.heat.Lcu', L_cu);
book_put('ch02.heat.dTblock', dTc_block);
book_put('ch02.heat.foeig', Fo_eig);
book_put('ch02.heat.fopos', Fo_pos);
book_check(Fo_eig > Fo_pos && dTc_block < 0, 'ch02_wp8_heat.m: Fo_eig > Fo_pos && dTc_block < 0');
book_check(blow > 1e3 && abs(p_be - 1) < 0.15 && abs(p_cn - 2) < 0.15, 'ch02_wp8_heat.m: blow > 1e3 && abs(p_be - 1) < 0.15 && abs(p_cn - 2) < 0.15');

