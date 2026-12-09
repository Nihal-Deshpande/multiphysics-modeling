% Worked Problem 3.1 -- A logic pulse through an RC filter: what reaches the receiver.
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'common'));
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'ch02'));
% BEGIN given
R = 1e3; C = 10e-9; V = 3.3; T_w = 20e-6; V_th = 0.7 * V;
% END given
% BEGIN solve
tau = R * C;
ev = @(t, v) deal(v - V_th, 0, 1);
o1 = odeset('RelTol', 1e-10, 'AbsTol', 1e-12, 'Events', ev);
o2 = odeset('RelTol', 1e-10, 'AbsTol', 1e-12);
[t1, v1, te] = ode45(@(t, v) (V - v) / tau, [0, T_w], 0, o1);
[t2, v2] = ode45(@(t, v) (0 - v) / tau, [T_w, 3 * T_w], v1(end), o2);
peak = v1(end); t_th = te(1); v_end = v2(end);
peak_exact = V * (1 - exp(-T_w / tau));
t_th_exact = tau * log(V / (V - V_th));
f_c = 1 / (2 * pi * tau);
t_g = 50e-6; w_g = 1e-6; t_run = 200e-6; tol = 1e-6;
u_g = @(t) V * (t >= t_g && t < t_g + w_g);
[ts, ys, nf_one] = dp45(@(t, y) (u_g(t) - y) / tau, t_run, 0, tol, tol);
miss = max(abs(ys(:)));
[~, yb] = dp45(@(t, y) (V - y) / tau, w_g, 0, tol, tol);
glitch = yb(end, 1);
% END solve
book_put('ch03.rc.R', R);
book_put('ch03.rc.C', C);
book_put('ch03.rc.tau', tau);
book_put('ch03.rc.V', V);
book_put('ch03.rc.Tw', T_w);
book_put('ch03.rc.Vth', V_th);
book_put('ch03.rc.fc', f_c);
book_put('ch03.rc.peak', peak);
book_put('ch03.rc.tth', t_th);
book_put('ch03.rc.vend', v_end);
book_put('ch03.rc.errpeak', abs(peak - peak_exact) / peak_exact);
book_put('ch03.rc.errtth', abs(t_th - t_th_exact) / t_th_exact);
book_put('ch03.rc.wg', w_g);
book_put('ch03.rc.tg', t_g);
book_put('ch03.rc.trun', t_run);
book_put('ch03.rc.miss', miss);
book_put('ch03.rc.nfmiss', nf_one);
book_put('ch03.rc.glitch', glitch);
book_check(miss == 0, 'ch03_wp1_rc_pulse: miss == 0');
book_check(abs(peak - peak_exact) < 1e-8 && abs(t_th - t_th_exact) < 1e-12, 'ch03_wp1_rc_pulse: abs(peak - peak_exact) < 1e-8 && abs(t_th - t_th_exact) < 1e-12');
