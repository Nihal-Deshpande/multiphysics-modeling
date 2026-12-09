% Chapter 3 exercises -- givens and answers (answers go to the answers appendix)
% Runs in MATLAB and GNU Octave.
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, '..', 'common'));
addpath(fullfile(here, '..', 'ch02'));

% 3.1 RL circuit switched onto a battery
L1 = 10e-3; R1 = 50; V1 = 12; t1 = 0.5e-3; tau1 = L1 / R1;
book_put('ch03.ex.L1', L1); book_put('ch03.ex.R1', R1); book_put('ch03.ex.V1', V1); book_put('ch03.ex.t1', t1);
book_put('ch03.ex.tau1', tau1);
book_put('ch03.ex.i1', V1 / R1 * (1 - exp(-t1 / tau1)));
book_check(abs(tau1 * (V1 / R1 / tau1 * exp(-t1 / tau1)) + V1 / R1 * (1 - exp(-t1 / tau1)) - V1 / R1) < 1e-12, 'ch03_exercises: abs(tau1 * (V1 / R1 / tau1 * exp(-t1 / tau1)) + V1 / R1 * (1 - exp(-t1 / tau1)) - V1 / R1) < 1e-12');

% 3.2 rise time from a sampled record, by linear interpolation
tau2 = 1e-6; dt2 = 50e-9; t2 = (0:200)' * dt2; y2 = 1 - exp(-t2 / tau2);
cross = @(lev) interp1(y2(find(y2 >= lev, 1) - 1:find(y2 >= lev, 1)), ...
                       t2(find(y2 >= lev, 1) - 1:find(y2 >= lev, 1)), lev);
tr2 = cross(0.9) - cross(0.1);
book_put('ch03.ex.tau2', tau2); book_put('ch03.ex.dt2', dt2);
book_put('ch03.ex.tr2', tr2);
book_put('ch03.ex.err2', (tr2 / (tau2 * log(9)) - 1) * 100);

% 3.3 settling of a thermocouple to 0.5 %
tau3 = 0.8; p3 = 0.5;
book_put('ch03.ex.tau3', tau3); book_put('ch03.ex.p3', p3);
book_put('ch03.ex.ts3', tau3 * log(100 / p3));

% 3.4 fastest square wave through the filter of Worked Problem 3.1
tau4 = 10e-6; V4 = 3.3; q = min(1 / 0.7 - 1, 0.3 / 0.7);
f4 = 1 / (-2 * tau4 * log(q));
vmax = V4 / (1 + exp(-1 / (2 * f4 * tau4)));
book_check(abs(vmax - 0.7 * V4) < 1e-12, 'ch03_exercises: abs(vmax - 0.7 * V4) < 1e-12');
book_put('ch03.ex.V4', V4);
book_put('ch03.ex.f4', f4);

% 3.5 half-sine pulse of length tau, by the convolution integral (trapezoid rule)
t5 = linspace(0, 3, 3001)'; u5 = sin(pi * t5) .* (t5 <= 1); y5 = zeros(size(t5));
for n = 2:numel(t5)
    g = exp(-(t5(n) - t5(1:n))) .* u5(1:n);
    y5(n) = sum((g(2:end) + g(1:end-1)) / 2 .* diff(t5(1:n)));
end
[pk, ip] = max(y5);
book_put('ch03.ex.peak5', pk);
book_put('ch03.ex.tpeak5', t5(ip));

% 3.6 three Biot numbers (h Lc / k, Lc = V/A)
book_put('ch03.ex.d6a', 1e-3); book_put('ch03.ex.h6a', 20);
book_put('ch03.ex.d6b', 6e-3); book_put('ch03.ex.h6b', 50);
book_put('ch03.ex.d6c', 50e-3); book_put('ch03.ex.h6c', 200);
book_put('ch03.ex.Bi6a', 20 * (1e-3 / 4) / 401);
book_put('ch03.ex.Bi6b', 50 * (6e-3 / 2) / 1.4);
book_put('ch03.ex.Bi6c', 200 * (50e-3 / 4) / 14.9);

% 3.7 fifty balls of Worked Problem 3.4 into 0.5 L of the same oil at 40 degC
N7 = 50; d7 = 10e-3; rho7 = 7832; h7 = 500;
c7 = interp1([300, 400, 600], [434, 487, 559], (300 + 100) / 2 + 273.15);
rho_oil = 876; c_oil = 1964; V_oil = 0.5e-3;
Cb = N7 * rho7 * c7 * pi * d7^3 / 6; Cw = rho_oil * c_oil * V_oil;
hA = N7 * h7 * pi * d7^2; Tb0 = 300; Tw0 = 40; Tev7 = 100;
Tf7 = (Cb * Tb0 + Cw * Tw0) / (Cb + Cw);
ev = @(t, T) deal(T(1) - Tev7, 1, -1);
o = odeset('RelTol', 1e-10, 'AbsTol', 1e-10, 'Events', ev);
[~, ~, te] = ode45(@(t, T) [-hA * (T(1) - T(2)) / Cb; hA * (T(1) - T(2)) / Cw], ...
                   [0, 200], [Tb0; Tw0], o);
lam7 = hA / Cb + hA / Cw;
t7exact = log((Tb0 - Tf7) / (Tev7 - Tf7)) / lam7;
book_check(abs(te(1) - t7exact) < 1e-7 * t7exact, 'ch03_exercises: abs(te(1) - t7exact) < 1e-7 * t7exact');
book_put('ch03.ex.N7', N7); book_put('ch03.ex.V7', V_oil); book_put('ch03.ex.Tw7', Tw0);
book_put('ch03.ex.Tev7', Tev7); book_put('ch03.ex.rho7', rho_oil); book_put('ch03.ex.c7', c_oil);
book_put('ch03.ex.Tf7', Tf7);
book_put('ch03.ex.t7', te(1));
book_put('ch03.ex.lam7', 1 / lam7);
tau7 = rho7 * c7 * (d7 / 6) / h7;
book_put('ch03.ex.t7inf', tau7 * log((Tb0 - Tw0) / (Tev7 - Tw0)));

% 3.8 the lifetime fit of Worked Problem 3.3 with a 5 LSB threshold
lsb = 1.1 / 2^10; t8 = (0:200)' * 1e-6;
v8 = floor(exp(-t8 / 20e-6) / lsb + 0.5) * lsb; m = v8 >= 5 * lsb;
p = polyfit(t8(m), log(v8(m)), 1);
book_put('ch03.ex.thr8', 5);
book_put('ch03.ex.tau8', -1 / p(1));

% 3.9 three readings of a cooling probe
y = [80, 52, 37];
book_put('ch03.ex.tau9', 10 / log((y(1) - y(2)) / (y(2) - y(3))));
book_put('ch03.ex.Tinf9', (y(1) * y(3) - y(2)^2) / (y(1) + y(3) - 2 * y(2)));
book_put('ch03.ex.y9a', y(1)); book_put('ch03.ex.y9b', y(2)); book_put('ch03.ex.y9c', y(3));
book_put('ch03.ex.dt9', 10);
yk = [80, 50, 35]; Tk9 = (yk(1) * yk(3) - yk(2)^2) / (yk(1) + yk(3) - 2 * yk(2));
book_check(abs(10 / log((yk(1) - yk(2)) / (yk(2) - yk(3))) - 10 / log(2)) < 1e-12 && abs(Tk9 - 20) < 1e-12, 'ch03_exercises: abs(10 / log((yk(1) - yk(2)) / (yk(2) - yk(3))) - 10 / log(2)) < 1e-12 && abs(Tk9 - 20) < 1e-12');
book_put('ch03.ex.yk9a', yk(1)); book_put('ch03.ex.yk9b', yk(2)); book_put('ch03.ex.yk9c', yk(3));
book_put('ch03.ex.Tk9', Tk9);

% 3.10 the book's Dormand-Prince solver at two tolerances on a step response
tols = [1e-3, 1e-6]; keys = {'a', 'b'};
for j = 1:2
    [ts, ys, nf] = dp45(@(t, y) 1 - y, 5, 0, tols(j), tols(j));
    book_put(['ch03.ex.err10', keys{j}], max(abs(ys(:, 1) - (1 - exp(-ts(:))))));
    book_put(['ch03.ex.nf10', keys{j}], nf);
end

% 3.11 a thin copper wire as a fuse (constant resistivity)
d11 = 0.2e-3; I11 = 10; h11 = 50; T11 = 25; Tm = 1085; rho20 = 1.7241e-8; alpha20 = 3.93e-3;
A11 = pi * d11^2 / 4;
P11 = I11^2 * rho20 / A11;
dT11 = P11 / (h11 * pi * d11); tau11 = 8933 * 385 * (d11 / 4) / h11;
ev = @(t, T) deal(T - Tm, 1, 1);
o = odeset('RelTol', 1e-10, 'AbsTol', 1e-10, 'Events', ev);
[~, ~, te] = ode45(@(t, T) (T11 + dT11 - T) / tau11, [0, 10 * tau11], T11, o);
book_check(abs(te(1) - tau11 * log(dT11 / (dT11 - (Tm - T11)))) < 1e-7 * te(1), 'ch03_exercises: abs(te(1) - tau11 * log(dT11 / (dT11 - (Tm - T11)))) < 1e-7 * te(1)');
book_put('ch03.ex.dT11', dT11);
book_put('ch03.ex.tau11', tau11);
book_put('ch03.ex.t11', te(1));
t11 = te(1);
book_put('ch03.ex.d11', d11); book_put('ch03.ex.I11', I11); book_put('ch03.ex.h11', h11);
book_put('ch03.ex.Ta11', T11); book_put('ch03.ex.Tm11', Tm); book_put('ch03.ex.alpha11', alpha20);
C11 = 8933 * 385 * A11; gain11 = I11^2 * rho20 * alpha20 / A11; loss11 = h11 * pi * d11;
lam11 = (gain11 - loss11) / C11; Ic11 = sqrt(loss11 * A11 / (rho20 * alpha20));
ev = @(t, T) deal(T - Tm, 1, 1);
o = odeset('RelTol', 1e-10, 'AbsTol', 1e-10, 'Events', ev);
[~, ~, te] = ode45(@(t, T) (I11^2 * rho20 * (1 + alpha20 * (T - 20)) / A11 - loss11 * (T - T11)) / C11, ...
                   [0, 10 * tau11], T11, o);
book_check(lam11 > 0 && Ic11 < I11 && te(1) < t11, 'ch03_exercises: lam11 > 0 && Ic11 < I11 && te(1) < t11');
book_put('ch03.ex.gain11', gain11); book_put('ch03.ex.loss11', loss11);
Teq11 = (I11^2 * rho20 * (1 - 20 * alpha20) / A11 + loss11 * T11) / (loss11 - gain11);
book_put('ch03.ex.Teq11', Teq11);
book_put('ch03.ex.lam11', lam11); book_put('ch03.ex.Ic11', Ic11); book_put('ch03.ex.tb11', te(1));

% 3.12 lag compensation for the thermistor of Worked Problem 3.6
tau12 = 2225 * 835 * (1e-3 / 6) / 100; r12 = 2;
t12 = (0:0.5:120)'; oven = 25 + r12 * min(t12, 60);
Ts = (t12 <= 60) .* (oven - r12 * tau12 * (1 - exp(-t12 / tau12))) + ...
     (t12 > 60) .* (145 - r12 * tau12 * (1 - exp(-60 / tau12)) * exp(-(t12 - 60) / tau12));
est = Ts(2:end-1) + tau12 * (Ts(3:end) - Ts(1:end-2)) / 1.0;
tm = t12(2:end-1); ov = oven(2:end-1); ramp = tm >= 5 * tau12 & tm <= 59.5;
book_put('ch03.ex.err12', max(abs(est(ramp) - ov(ramp))));
err_all = est - ov; [~, k12] = max(abs(err_all)); [ov12, ko] = max(err_all);
book_check(tm(k12) == 60 && err_all(k12) < 0, 'ch03_exercises: tm(k12) == 60 && err_all(k12) < 0');
book_put('ch03.ex.dt12', 0.5);
book_put('ch03.ex.big12', err_all(k12)); book_put('ch03.ex.tbig12', tm(k12));
book_put('ch03.ex.over12', ov12); book_put('ch03.ex.tover12', tm(ko));
book_put('ch03.ex.pred12', -tau12 * 0.5 * (r12 / tau12) / 4);

% 3.13 load resistor for a 10 MHz photodiode front end
RL13 = 1 / (2 * pi * 10e6 * 10e-12);
book_put('ch03.ex.f13', 10e6);
book_put('ch03.ex.RL13', RL13);
book_put('ch03.ex.V13', 50e-6 * RL13);

% 3.14 Biot number at which the lumped model is 5 % optimistic for a sphere
lo = 0.01; hi = 1.0;
for it = 1:100
    Bi = (lo + hi) / 2; z = sphere_roots(Bi, 40);
    Cn = 4 * (sin(z) - z .* cos(z)) ./ (2 * z - sin(2 * z));
    a = 0; b = 100 / Bi;
    for k = 1:200
        mm = (a + b) / 2;
        if sum(Cn .* exp(-z.^2 * mm)) > 0.3, a = mm; else, b = mm; end
    end
    if ((a + b) / 2) / (log(1 / 0.3) / (3 * Bi)) - 1 < 0.05, lo = Bi; else, hi = Bi; end
end
book_put('ch03.ex.Bi14', (lo + hi) / 2);
book_put('ch03.ex.Bil14', (lo + hi) / 6);

% 3.15 bulk lifetime and surface recombination from two wafers
x = [1, 2 / 200e-6; 1, 2 / 500e-6] \ [1 / 50e-6; 1 / 80e-6];
book_put('ch03.ex.tb15', 1 / x(1));
book_put('ch03.ex.S15', x(2));
book_put('ch03.ex.Wa15', 200e-6); book_put('ch03.ex.Wb15', 500e-6);
book_put('ch03.ex.ta15', 50e-6); book_put('ch03.ex.tbb15', 80e-6);
book_put('ch03.ex.Bis15', x(2) * 500e-6 / (2 * 1400e-4 * 0.025852));
tk15 = 1 / (1 / 100e-6 + 2 * 1 / 200e-6); book_check(abs(tk15 - 50e-6) < 1e-15, 'ch03_exercises: abs(tk15 - 50e-6) < 1e-15');
book_put('ch03.ex.tbk15', 100e-6); book_put('ch03.ex.Sk15', 1); book_put('ch03.ex.tk15', tk15);

% 3.16 a relay coil with a freewheel diode
tau16 = 0.1 / 200; Iss = 24 / 200;
book_put('ch03.ex.L16', 0.1); book_put('ch03.ex.R16', 200); book_put('ch03.ex.V16', 24);
book_put('ch03.ex.Ion16', 80e-3); book_put('ch03.ex.Ioff16', 30e-3); book_put('ch03.ex.Vd16', 0.7);
book_put('ch03.ex.tau16', tau16);
book_put('ch03.ex.on16', tau16 * log(Iss / (Iss - 80e-3)));
book_put('ch03.ex.off16', tau16 * log((Iss + 0.7 / 200) / (30e-3 + 0.7 / 200)));

% 3.17 the filter of Worked Problem 3.1 starts at 1.2 V when the step arrives
book_put('ch03.ex.y17', 1.2);
book_put('ch03.ex.t17', 10e-6 * log((3.3 - 1.2) / (3.3 - 0.7 * 3.3)));
% 3.18 final-value problem: reading 60.0 degC at 5 s in a 20 degC bath
tau18 = 2225 * 835 * (1e-3 / 6) / 100;
book_put('ch03.ex.T18', 20 + 40 * exp(5 / tau18));
book_put('ch03.ex.dT18', 0.1 * exp(5 / tau18));
book_put('ch03.ex.T18r', 60); book_put('ch03.ex.t18', 5); book_put('ch03.ex.Ta18', 20); book_put('ch03.ex.u18', 0.1);
book_put('ch03.ex.g18', exp(5 / tau18));
T0 = @(ta) 20 + 40 * exp(5 / ta);
book_put('ch03.ex.T18two', T0(tau18)); book_put('ch03.ex.ut18', 10); book_put('ch03.ex.tau18', tau18);
book_put('ch03.ex.dTt18', (T0(0.9 * tau18) - T0(1.1 * tau18)) / 2);
% 3.19 narrowest unit-area pulse whose peak is within 5 % of the impulse response
lo = 1e-6; hi = 1;
for it = 1:200
    m = (lo + hi) / 2;
    if (1 - exp(-m)) / m > 0.95, lo = m; else, hi = m; end
end
book_put('ch03.ex.w19', (lo + hi) / 2);
% 3.20 flux ratio of a 100 um region: insulated and ohmic back
w20 = 100e-6 / sqrt(1400e-4 * 0.025852 * 10e-6);
book_put('ch03.ex.rins20', tanh(w20));
book_put('ch03.ex.rohm20', coth(w20));
book_put('ch03.ex.W20', 100e-6);

% 3.21 oven programme 20 + 2t + 0.01t^2 read by a sensor of tau = 0.5 min
a = [20, 2, 0.01]; tau = 0.5; c = zeros(1, 3); c(3) = a(3);
for k = 2:-1:1, c(k) = a(k) - k * tau * c(k + 1); end
book_put('ch03.ex.lag21', polyval(fliplr(a), 30) - polyval(fliplr(c), 30));
book_put('ch03.ex.tau21', 0.5); book_put('ch03.ex.t21', 30);
% 3.22 two 2 nC packets into 10 kohm, 100 pF holding 1.0 V, at 0 and 0.5 us
tau = 1e-6; J = 2e-9 / 100e-12;
v22 = (1 + J) * exp(-0.5) + J;
book_put('ch03.ex.v22', v22);
book_put('ch03.ex.C22', 100e-12); book_put('ch03.ex.R22', 10e3); book_put('ch03.ex.Q22', 2e-9);
book_put('ch03.ex.y22', 1.0); book_put('ch03.ex.ts22', 0.5e-6); book_put('ch03.ex.Vl22', 5);
book_put('ch03.ex.t22', 0.5e-6 + tau * log(v22 / 5));
% 3.23 body with tau = 20 s, K = 0.1 K/W, fed 50 W e^{-t/5 s}
tau = 20; tu = 5; c = 0.1 * 50 * tu / (tu - tau);
tpk = tau * tu / (tu - tau) * log(tu / tau);
book_put('ch03.ex.tau23', 20); book_put('ch03.ex.K23', 0.1); book_put('ch03.ex.P23', 50); book_put('ch03.ex.tu23', 5);
book_put('ch03.ex.tpk23', tpk);
book_put('ch03.ex.ypk23', c * (exp(-tpk / tu) - exp(-tpk / tau)));
book_put('ch03.ex.yimp23', 0.1 * 50 * tu / tau);
[~, y] = ode45(@(t, y) (0.1 * 50 * exp(-t / tu) - y) / tau, [0, tpk], 0, odeset('RelTol', 1e-11, 'AbsTol', 1e-12));
book_check(abs(y(end) - c * (exp(-tpk / tu) - exp(-tpk / tau))) < 1e-8, 'ch03_exercises: abs(y(end) - c * (exp(-tpk / tu) - exp(-tpk / tau))) < 1e-8');
% 3.24 observed orders of the sifting error, f = exp, a = 0
e = zeros(2, 2); Tws = [0.1, 0.05];
for j = 1:2
    Tw = Tws(j);
    t = linspace(0, Tw, 20001); e(1, j) = abs(trapz(t, exp(t)) / Tw - 1);
    t = linspace(-12 * Tw, 12 * Tw, 20001);
    g = exp(-0.5 * (t / Tw).^2) / (Tw * sqrt(2 * pi));
    e(2, j) = abs(trapz(t, exp(t) .* g) - 1);
end
book_put('ch03.ex.ord24r', log2(e(1, 1) / e(1, 2)));
book_put('ch03.ex.ord24g', log2(e(2, 1) / e(2, 2)));
% 3.25 switch-on phase without a transient, 50 Hz into tau = 5 ms
book_put('ch03.ex.f25', 50); book_put('ch03.ex.tau25', 5e-3);
book_put('ch03.ex.phi25', atan(2 * pi * 50 * 5e-3) * 180 / pi);
