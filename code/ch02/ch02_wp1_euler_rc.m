% Worked Problem 2.1 -- Euler's method on the RC circuit: measuring the order
% Runs in MATLAB and GNU Octave.
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'common'));

% BEGIN given
V_s = 5.0;        % source voltage, V
R = 10e3;         % resistance, ohm
C = 100e-9;       % capacitance, F
% END given

% BEGIN solve
tau = R * C;                                   % time constant, s
t_end = 5 * tau;                               % simulate five time constants

rhs = @(t, y) (V_s - y(1)) / (R * C);          % C dv/dt = (V_s - v) / R

Ns = [10, 20, 40, 80, 160, 320, 640];          % number of steps
errs = zeros(size(Ns));
for k = 1:numel(Ns)
    [t, y] = euler_fixed(rhs, t_end, 0, Ns(k));
    v_exact = V_s * (1 - exp(-t / tau));
    errs(k) = max(abs(y(:, 1) - v_exact));     % max-norm error, V
end
p = log2(errs(1:end-1) ./ errs(2:end));        % observed order, each halving
% END solve

% BEGIN unstable
h_big = 2.5 * tau;                             % a step larger than 2 tau
g = 1 - h_big / tau;                           % Euler's growth factor per step
[t, y] = euler_fixed(rhs, 20 * h_big, 0, 20);
v_20 = y(end, 1);                              % voltage after 20 steps, V
% END unstable

book_put('ch02.euler.Vs', V_s);
book_put('ch02.euler.R', R);
book_put('ch02.euler.C', C);
book_put('ch02.euler.tau', tau);
for k = 1:numel(Ns)
    book_put(sprintf('ch02.euler.dt%d', Ns(k)), t_end / Ns(k));
    book_put(sprintf('ch02.euler.err%d', Ns(k)), errs(k));
end
for k = 2:numel(Ns)
    book_put(sprintf('ch02.euler.p%d', Ns(k)), p(k - 1));
end
book_put('ch02.euler.ratio', errs(end-1) / errs(end));
book_put('ch02.euler.g', g);
book_put('ch02.euler.big', h_big / tau);
book_put('ch02.euler.vtwenty', v_20);
book_check(abs(p(end) - 1) < 0.01, 'ch02_wp1_euler_rc.m: first order, as theory says');
book_check(abs(v_20 - V_s) > 1e3, 'ch02_wp1_euler_rc.m: the large step blows up');
