% Section 1.6 -- Families of solutions of the charging circuit.
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, '..', 'common'));
% BEGIN given
V_s = 5.0; tau = 1e-3;
% END given
% BEGIN solve
% every member v = V_s + A exp(-t/tau) solves tau v' + v = V_s; check one by RK4
[t, y] = rk4_fixed(@(t, v) (V_s - v) / tau, 4 * tau, 10.0, 400);
err = max(abs(y(:, 1) - (V_s + (10.0 - V_s) * exp(-t / tau))));
% END solve
book_put('ch01.fam.Vs', V_s);
book_check(err < 1e-6, 'check failed: err < 1e-6');
