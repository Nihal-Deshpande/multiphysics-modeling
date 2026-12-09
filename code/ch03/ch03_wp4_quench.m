% Worked Problem 3.4 -- Cooling a steel ball in oil: is one temperature enough?
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'common'));
% BEGIN given
d = 10e-3; h = 500; T_i = 300; T_oil = 40; T_safe = 100;
rho = 7832; T_tab = [300, 400, 600]; c_tab = [434, 487, 559]; k_tab = [63.9, 58.7, 48.8];
% END given
% BEGIN solve
T_mean = (T_i + T_safe) / 2 + 273.15;
c = interp1(T_tab, c_tab, T_mean); k = interp1(T_tab, k_tab, T_mean);
k_min = interp1(T_tab, k_tab, T_i + 273.15);
L_c = d / 6; Bi = h * L_c / k; Bi_max = h * L_c / k_min; tau = rho * c * L_c / h;
ev = @(t, T) deal(T - T_safe, 1, -1);
o = odeset('RelTol', 1e-10, 'AbsTol', 1e-10, 'Events', ev);
[t, T, te] = ode45(@(t, T) -(T - T_oil) / tau, [0, 10 * tau], T_i, o);
t_safe = te(1);
t_exact = tau * log((T_i - T_oil) / (T_safe - T_oil));
Q = rho * c * pi * d^3 / 6 * (T_i - T_safe);
[t, T, te] = ode45(@(t, T) -h * (T - T_oil) / (rho * L_c * interp1(T_tab, c_tab, T + 273.15)), ...
                   [0, 10 * tau], T_i, o);
t_var = te(1);
tau_300 = rho * c_tab(1) * L_c / h;
t_300 = tau_300 * log((T_i - T_oil) / (T_safe - T_oil));
% the c_p(T) model is separable: t = int rho L_c c_p(T) / (h (T - T_oil)) dT
t_quad = quadgk(@(T) rho * L_c * interp1(T_tab, c_tab, T + 273.15) ./ (h * (T - T_oil)), ...
                T_safe, T_i, 'Waypoints', 400 - 273.15, 'RelTol', 1e-12, 'AbsTol', 0);
% END solve
book_put('ch03.q.d', d);
book_put('ch03.q.h', h);
book_put('ch03.q.Ti', T_i);
book_put('ch03.q.Toil', T_oil);
book_put('ch03.q.Tsafe', T_safe);
book_put('ch03.q.Tmean', T_mean);
book_put('ch03.q.rho', rho);
book_put('ch03.q.c', c);
book_put('ch03.q.k', k);
book_put('ch03.q.cthree', c_tab(1));
book_put('ch03.q.cfour', c_tab(2));
book_put('ch03.q.csix', c_tab(3));
book_put('ch03.q.kthree', k_tab(1)); book_put('ch03.q.kfour', k_tab(2)); book_put('ch03.q.ksix', k_tab(3));
book_put('ch03.q.TmeanC', T_mean - 273.15);
book_put('ch03.q.quaderr', abs(t_quad - t_var) / t_var);
book_put('ch03.q.Lc', L_c);
book_put('ch03.q.Bi', Bi);
book_put('ch03.q.Bimax', Bi_max);
book_put('ch03.q.tau', tau);
book_put('ch03.q.tsafe', t_safe);
book_put('ch03.q.err', abs(t_safe - t_exact) / t_exact);
book_put('ch03.q.Q', Q);
book_put('ch03.q.tvar', t_var);
book_put('ch03.q.dvar', (t_safe / t_var - 1) * 100);
book_put('ch03.q.tthree', t_300);
book_put('ch03.q.dthree', (1 - t_300 / t_safe) * 100);
book_check(abs(t_safe - t_exact) < 1e-7 * t_exact && Bi_max < 0.1, 'ch03_wp4_quench: abs(t_safe - t_exact) < 1e-7 * t_exact && Bi_max < 0.1');
book_check(abs(t_safe / t_var - 1) < 0.03, 'ch03_wp4_quench: abs(t_safe / t_var - 1) < 0.03');
