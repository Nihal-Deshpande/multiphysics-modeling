% Section 3.2 -- Test signals, the Dirac delta and the impulse as a jump.
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'common'));
% BEGIN given
eps_num = [0.1, 0.01]; a_sift = 1;
C_rc = 10e-9; Q_rc = 10e-9;
R_lam = 0.5; C_pd = 10e-12; E_opt = 1e-12;
d_b = 10e-3; rho_b = 7832; c_b = 434; E_heat = 10; k_b = 63.9;
% END given
% BEGIN solve
key = {'01', '001'};
for j = 1:2
    e = eps_num(j);
    rel = expm1(e) / e - 1;
    % closed form against a solver run in two pieces (during and after the pulse)
    o = odeset('RelTol', 1e-12, 'AbsTol', 1e-14);
    [~, y1] = ode45(@(t, y) 1 / e - y, [0, e], 0, o);
    [~, y2] = ode45(@(t, y) -y, [e, 6], y1(end), o);
    book_check(abs(y2(end) * exp(6) - 1 - rel) < 1e-9, 'ch03_signals: abs(y2(end) * exp(6) - 1 - rel) < 1e-9');
    t = linspace(a_sift - 12 * e, a_sift + 12 * e, 200001);
    g = exp(-0.5 * ((t - a_sift) / e).^2) / (e * sqrt(2 * pi));
    sift = trapz(t, cos(t) .* g) - cos(a_sift);
    book_check(abs(sift - cos(a_sift) * expm1(-e^2 / 2)) < 1e-10, 'ch03_signals: abs(sift - cos(a_sift) * expm1(-e^2 / 2)) < 1e-10');
    book_put(['ch03.sig.rel', key{j}], rel * 100);
    book_put(['ch03.sig.sift', key{j}], abs(sift));
end
t = linspace(-1, 3, 40001); dt = t(2) - t(1);
p = ((t >= 0) - (t >= 0.01)) / 0.01;
run = cumsum(p) * dt;
step_err = max(abs(run(t > 0.02) - 1));
V_b = pi / 6 * d_b^3;
% END solve
book_put('ch03.sig.steperr', step_err);
book_put('ch03.sig.Qrc', Q_rc);
book_put('ch03.sig.dVrc', Q_rc / C_rc);
book_put('ch03.sig.Eopt', E_opt);
book_put('ch03.sig.dVpd', R_lam * E_opt / C_pd);
book_put('ch03.sig.Eheat', E_heat);
book_put('ch03.sig.Cb', rho_b * c_b * V_b);
book_put('ch03.sig.dTb', E_heat / (rho_b * c_b * V_b));
book_put('ch03.sig.teqb', (d_b / 2)^2 / (pi^2 * k_b / (rho_b * c_b)));
book_check(step_err < 1e-3, 'ch03_signals: step_err < 1e-3');
