% Worked Problem 1.5 -- Series RLC step response and its analogues (electrical)
% Runs in MATLAB and GNU Octave.
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'common'));

% BEGIN given
V_s = 5.0;        % source voltage switched on at t = 0, V
R = 100.0;        % resistance, ohm
L = 10e-3;        % inductance, H
C = 100e-9;       % capacitance, F
m_car = 250.0;    % mechanical twin: sprung mass, kg
k_car = 25.0e3;   % mechanical twin: spring stiffness, N/m
F_car = 500.0;    % mechanical twin: force step, N
% END given

% BEGIN solve
omega_0 = 1 / sqrt(L * C);                     % natural angular frequency, rad/s
zeta = R / 2 * sqrt(C / L);                    % damping ratio (-)
omega_d = omega_0 * sqrt(1 - zeta^2);          % damped angular frequency, rad/s
t_peak = pi / omega_d;                         % time of the first peak, s
overshoot = exp(-pi * zeta / sqrt(1 - zeta^2));
v_peak = V_s * (1 + overshoot);                % exact peak capacitor voltage, V

% method B: integrate L di/dt + R i + v = V_s, C dv/dt = i with RK4; the
% resistor heat E_R is a third state, dE_R/dt = R i^2, stepped by the same RK4
rhs = @(t, y) [y(2) / C, (V_s - R * y(2) - y(1)) / L, R * y(2)^2];   % y = [v, i, E_R]

n_per = 40;                                     % steps per damped period
n_periods = 20;                                 % length of the run, damped periods
T_d = 2 * pi / omega_d;
[t, y] = rk4_fixed(rhs, n_periods * T_d, [0, 0, 0], n_periods * n_per);
v = y(:, 1);  i = y(:, 2);
v_peak_rk4 = y(n_per / 2 + 1, 1);              % t_peak = T_d / 2 is a grid point
err_peak = (v_peak_rk4 - v_peak) / v_peak;

% energy balance over the run: source = resistor + stored in L and C;
% the source delivers V_s times the charge it moved, V_s C v(end)
E_source = V_s * C * v(end);
E_R = y(end, 3);
E_stored = 0.5 * C * v(end)^2 + 0.5 * L * i(end)^2;
balance = (E_source - E_R - E_stored) / E_source;

% mechanical twin with the same zeta, driven by a force step
b_car = 2 * zeta * sqrt(k_car * m_car);        % damping coefficient, N s/m
f0_car = sqrt(k_car / m_car) / (2 * pi);       % natural frequency, Hz
tp_car = pi / (sqrt(k_car / m_car) * sqrt(1 - zeta^2));   % peak time, s
x_static = F_car / k_car;                      % static deflection, m
x_peak = x_static * (1 + overshoot);           % first peak, m
slow = omega_0 / sqrt(k_car / m_car);          % ratio of the time scales
% END solve

book_put('ch01.rlc.Vs', V_s);
book_put('ch01.rlc.R', R);
book_put('ch01.rlc.L', L);
book_put('ch01.rlc.C', C);
book_put('ch01.rlc.omegazero', omega_0);
book_put('ch01.rlc.fzero', omega_0 / (2 * pi));
book_put('ch01.rlc.zeta', zeta);
book_put('ch01.rlc.tpeak', t_peak);
book_put('ch01.rlc.overshoot', overshoot);
book_put('ch01.rlc.vpeak', v_peak);
book_put('ch01.rlc.vpeakrk', v_peak_rk4);
book_put('ch01.rlc.errpeak', abs(err_peak));
book_put('ch01.rlc.nper', n_per);
book_put('ch01.rlc.nperiods', n_periods);
book_put('ch01.rlc.Rcrit', 2 * sqrt(L / C));
book_put('ch01.rlc.peakratio', overshoot^2);
book_put('ch01.rlc.mcar', m_car);
book_put('ch01.rlc.kcar', k_car);
book_put('ch01.rlc.Fcar', F_car);
book_put('ch01.rlc.bcar', b_car);
book_put('ch01.rlc.fcar', f0_car);
book_put('ch01.rlc.tpcar', tp_car);
book_put('ch01.rlc.xstatic', x_static);
book_put('ch01.rlc.xpeak', x_peak);
book_put('ch01.rlc.slow', slow);
book_put('ch01.rlc.Esource', E_source);
book_put('ch01.rlc.balance', abs(balance));

% validation: the build stops if a check fails
book_check(abs(balance) < 1e-5, 'balance check failed');
book_check(abs(err_peak) < 1e-5, 'RK4 peak differs from the exact peak');
