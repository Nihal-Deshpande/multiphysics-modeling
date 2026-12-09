% Worked Problem 2.2 -- How accurate is the trapezoidal rule? (Ch. 1's balance check)
% Runs in MATLAB and GNU Octave.
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'common'));

% BEGIN given
V_s = 5.0;        % source voltage, V
R = 10e3;         % resistance, ohm
C = 100e-9;       % capacitance, F
% END given

% BEGIN solve
tau = R * C;
t_end = 10 * tau;
E_exact = 0.5 * C * V_s^2 * (1 - exp(-2 * t_end / tau));  % heat in R, J

Ns = [10, 20, 40, 80, 160, 320, 640];
E_trap = zeros(size(Ns));
for k = 1:numel(Ns)
    t = linspace(0, t_end, Ns(k) + 1);
    i = V_s / R * exp(-t / tau);               % exact current, A
    E_trap(k) = trapz(t, R * i.^2);            % resistor heat, J
end
err = abs(E_trap - E_exact) / E_exact;         % relative error
p = log2(err(1:end-1) ./ err(2:end));          % observed order

E_rich = (4 * E_trap(2:end) - E_trap(1:end-1)) / 3;   % Richardson: combine N and 2N
err_rich = abs(E_rich - E_exact) / E_exact;
p_rich = log2(err_rich(1:end-1) ./ err_rich(2:end));
% END solve

book_put('ch02.trap.Eexact', E_exact);
for k = 1:numel(Ns)
    book_put(sprintf('ch02.trap.err%d', Ns(k)), err(k));
end
for k = 2:numel(Ns)
    book_put(sprintf('ch02.trap.p%d', Ns(k)), p(k - 1));
    book_put(sprintf('ch02.trap.rich%d', Ns(k)), err_rich(k - 1));
end
book_put('ch02.trap.prich', p_rich(end - 1));
book_check(abs(p(end) - 2) < 0.01, 'ch02_wp2_trapezoid.m: second order');
book_check(abs(p_rich(end - 1) - 4) < 0.05, 'ch02_wp2_trapezoid.m: Richardson lifts it to fourth');
