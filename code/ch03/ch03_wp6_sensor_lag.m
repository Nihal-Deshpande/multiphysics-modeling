% Worked Problem 3.6 -- A thermistor in an oven that is ramping: how far behind is the reading?
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'common'));
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'ch02'));
% BEGIN given
d = 1e-3; rho = 2225; c = 835; k = 1.4; h = 100;
T_0 = 25; rate = 2; t_ramp = 60; t_end = 120; tol = 0.1;
k_air = 0.0263; sigma_SB = 5.670374419e-8;
% END given
% BEGIN solve
L_c = d / 6; Bi = h * L_c / k; tau = rho * c * L_c / h;
T_hold = T_0 + rate * t_ramp;
h_min = 2 * k_air / d; dissip = h * pi * d^2; p_max = 0.1 * tol * dissip;
h_rad_max = 4 * sigma_SB * (T_hold + 273.15)^3; tau_rad = tau * h / (h + h_rad_max);
dlag_rad = rate * tau * (1 - exp(-t_ramp / tau)) - rate * tau_rad * (1 - exp(-t_ramp / tau_rad));
oven = @(t) T_0 + rate * min(t, t_ramp);
f = @(t, T) (oven(t) - T) / tau;
o = odeset('RelTol', 1e-10, 'AbsTol', 1e-10);
[t1, T1] = ode45(f, [0, t_ramp], T_0, o);
[t2, T2] = ode45(f, [t_ramp, t_end], T1(end), o);
lag_ramp = T_hold - T1(end);
lag_exact = rate * tau * (1 - exp(-t_ramp / tau));
t_settle = tau * log(lag_ramp / tol);
loose = 1e-4;
end_exact = T_hold - lag_exact * exp(-(t_end - t_ramp) / tau);
[ta, ya, nf_one, rej_one] = dp45(f, t_end, T_0, loose, loose);
[tb, yb, nf_a, rej_a] = dp45(f, t_ramp, T_0, loose, loose);
[tc, yc, nf_b, rej_b] = dp45(@(t, y) f(t + t_ramp, y), t_end - t_ramp, yb(end, :), loose, loose);
err_one = abs(ya(end, 1) - end_exact); err_split = abs(yc(end, 1) - end_exact);
% END solve
book_put('ch03.lag.d', d);
book_put('ch03.lag.h', h);
book_put('ch03.lag.Tzero', T_0);
book_put('ch03.lag.rate', rate);
book_put('ch03.lag.tramp', t_ramp);
book_put('ch03.lag.Thold', T_hold);
book_put('ch03.lag.tol', tol);
book_put('ch03.lag.Bi', Bi);
book_put('ch03.lag.hmin', h_min); book_put('ch03.lag.dissip', dissip); book_put('ch03.lag.pmax', p_max);
book_put('ch03.lag.hradmax', h_rad_max); book_put('ch03.lag.dlagrad', dlag_rad);
book_put('ch03.lag.tau', tau);
book_put('ch03.lag.lag', lag_ramp);
book_put('ch03.lag.tsettle', t_settle);
book_put('ch03.lag.loose', loose);
book_put('ch03.lag.errone', err_one);
book_put('ch03.lag.errsplit', err_split);
book_put('ch03.lag.errratio', err_one / err_split);
book_put('ch03.lag.nfone', nf_one);
book_put('ch03.lag.rejone', rej_one);
book_put('ch03.lag.nfsplit', nf_a + nf_b);
book_put('ch03.lag.rejsplit', rej_a + rej_b);
book_check(abs(lag_ramp - lag_exact) < 1e-8, 'ch03_wp6_sensor_lag: abs(lag_ramp - lag_exact) < 1e-8');
