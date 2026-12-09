% Worked Problem 2.3 -- Two coupled ODEs: the LC tank of an NFC tag (simple harmonic motion)
% Runs in MATLAB and GNU Octave.
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, '..', 'common'));
addpath(fullfile(here, '..', 'ch01'));

% BEGIN given
f_c = 13.56e6;    % reader carrier frequency (ISO/IEC 14443, 15693), Hz
L = 2.0e-6;       % inductance of the tag's printed loop antenna, H
C = 1 / ((2 * pi * f_c)^2 * L);   % tuning capacitance that puts f_0 on f_c, F
v_0 = 1.0;        % voltage on the tank when the reader pauses, V (current zero)
n_periods = 5;    % length of the run, in periods
% END given

% BEGIN solve
omega_0 = 1 / sqrt(L * C);                     % rad/s
T_p = 2 * pi / omega_0;                        % period, s

rhs = @(t, y) [-y(2) / C, y(1) / L];           % y = [v, i]; i flows out of C into L
energy = @(y) 0.5 * C * y(:, 1).^2 + 0.5 * L * y(:, 2).^2;   % stored energy, J

E_0 = 0.5 * C * v_0^2;

% Euler, 100 steps per period: the energy grows by (1 + (omega_0 dt)^2) per step
n_e = 100;
[t, y_e] = euler_fixed(rhs, n_periods * T_p, [v_0, 0], n_periods * n_e);
E_e = energy(y_e);
gain_num = E_e(end) / E_0;
dt = T_p / n_e;
gain_theory = (1 + (omega_0 * dt)^2)^(n_periods * n_e);

% RK4 on three grids: max error in v over the run, and the energy left at the end
n_list = [20, 40, 80];
errs = zeros(size(n_list));
for k = 1:numel(n_list)
    [t, y_r] = rk4_fixed(rhs, n_periods * T_p, [v_0, 0], n_periods * n_list(k));
    errs(k) = max(abs(y_r(:, 1) - v_0 * cos(omega_0 * t)));
    if n_list(k) == 20
        E_r = energy(y_r);
        drift_rk = E_r(end) / E_0 - 1;
    end
end
p_rk = log2(errs(1:end-1) ./ errs(2:end));
% END solve

book_put('ch02.lc.fc', f_c);
book_put('ch02.lc.L', L);
book_put('ch02.lc.C', C);
book_put('ch02.lc.vzero', v_0);
book_put('ch02.lc.periods', n_periods);
book_put('ch02.lc.fzero', omega_0 / (2 * pi));
book_put('ch02.lc.Tp', T_p);
book_put('ch02.lc.Ezero', E_0);
book_put('ch02.lc.neuler', n_e);
book_put('ch02.lc.gainnum', gain_num);
book_put('ch02.lc.gaintheory', gain_theory);
for k = 1:numel(n_list)
    book_put(sprintf('ch02.lc.err%d', n_list(k)), errs(k));
end
book_put('ch02.lc.p40', p_rk(1));
book_put('ch02.lc.p80', p_rk(2));
book_put('ch02.lc.driftrk', drift_rk);
book_check(abs(gain_num / gain_theory - 1) < 1e-10, 'ch02_wp3_lc_oscillator.m: Euler''s growth is exact theory');
book_check(abs(p_rk(end) - 4) < 0.1, 'ch02_wp3_lc_oscillator.m: RK4 is fourth order');

% Library defaults (RelTol 1e-3, AbsTol 1e-6) on the tank in scaled form,
% y1' = -y2, y2' = y1 (time in units of 1/omega_0). ode45 uses a max norm and
% SciPy's RK45 an RMS norm, so the twins agree only in magnitude.
def_errs = zeros(1, 2); n_def = [5, 50];
for k = 1:2
    [t_d, y_d] = ode45(@(t, y) [-y(2); y(1)], [0, 2 * pi * n_def(k)], [1; 0]);
    def_errs(k) = max(abs(y_d(:, 1) - cos(t_d)));
end
book_put('ch02.lc.deffive', def_errs(1));
book_put('ch02.lc.deffifty', def_errs(2));
book_check(def_errs(2) > 5 * def_errs(1), 'ch02_wp3_lc_oscillator.m: the error accumulates');
