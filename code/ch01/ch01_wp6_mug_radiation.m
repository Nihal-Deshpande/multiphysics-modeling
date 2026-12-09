% Worked Problem 1.6 -- How much of the mug's heat leaves by radiation? (thermal)
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'common'));
% BEGIN given
m = 0.30; c_p = 4190.0; A = 0.035;  % the mug of Worked Problem 1.2
h_total = 10.0;                     % its combined coefficient, W/(m^2 K)
T_0 = 85.0; T_inf = 21.0; T_drink = 60.0;  % degC
eps_s = 0.92;                       % glazed porcelain at 300 K, Cengel & Ghajar Table A-18
sigma = 5.670374419e-8;             % Stefan-Boltzmann constant, W/(m^2 K^4)
dT_meter = 1.0;                     % thermometer uncertainty, K
% END given

% BEGIN solve
K = 273.15;
Ti = T_inf + K; C_th = m * c_p;
h_rad = 4 * eps_s * sigma * Ti^3;               % radiation linearised at room temperature
h_c = h_total - h_rad;                          % the convective part of Ch. 1's coefficient
loss = @(T) A * (h_c * (T - T_inf) + eps_s * sigma * ((T + K).^4 - Ti^4));   % W

t_full = integral(@(T) C_th ./ loss(T), T_drink, T_0, 'AbsTol', 1e-12, 'RelTol', 1e-12);
t_lin = time_to_reach(T_drink, T_0, T_inf, C_th / (h_total * A));         % Ch. 1 model
T_mid = 0.5 * ((T_0 + T_drink) / 2 + K + Ti);
h_mid = h_c + 4 * eps_s * sigma * T_mid^3;
t_mid = time_to_reach(T_drink, T_0, T_inf, C_th / (h_mid * A));
share_start = eps_s * sigma * ((T_0 + K)^4 - Ti^4) * A / loss(T_0);
dt_meter = dT_meter * C_th / loss(T_drink);
n_rk = 400;
[t, y] = rk4_fixed(@(t, y) -loss(y) / C_th, t_full, T_0, n_rk);          % cross-check
T_end_err = abs(y(end, 1) - T_drink);
% END solve

book_check(abs(y(end, 1) - T_drink) < 1e-6, 'check failed: abs(y(end, 1) - T_drink) < 1e-6');
book_check(abs(t_mid - t_full) < dt_meter && dt_meter < abs(t_lin - t_full), 'check failed: abs(t_mid - t_full) < dt_meter && dt_meter < abs(t_lin - t_full)');
book_put('ch01.rad.eps', eps_s);
book_put('ch01.rad.hrad', h_rad);
book_put('ch01.rad.hc', h_c);
book_put('ch01.rad.share', share_start);
book_put('ch01.rad.tfull', t_full);
book_put('ch01.rad.tlin', t_lin);
book_put('ch01.rad.tmid', t_mid);
book_put('ch01.rad.errlin', t_lin / t_full - 1);
book_put('ch01.rad.errmid', t_mid / t_full - 1);
book_put('ch01.rad.hmid', h_mid);
book_put('ch01.rad.nrk', n_rk);
Tend_bound = 1e-10;
book_check(T_end_err < Tend_bound, 'check failed: T_end_err < Tend_bound');
book_put('ch01.rad.Tenderr', T_end_err);
book_put('ch01.rad.dTmeter', dT_meter);
book_put('ch01.rad.dtmeter', dt_meter);
