% Chapter 1 exercises -- givens and answers (answers go to Appendix A)
% Runs in MATLAB and GNU Octave.
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'common'));

% BEGIN solve
% 1.1 time constant of an RC pair
R1 = 4.7e3;
C1 = 2.2e-6;
tau1 = R1 * C1;
% 1.2 fraction of the temperature excess left after two time constants
frac2 = first_order_response(2.0, 1, 0, 1.0);
% 1.3 time for a 470 uF capacitor to charge from 0 V to 9 V via 1 kOhm from 12 V
R3 = 1.0e3;
C3 = 470e-6;
Vs3 = 12.0;
V3 = 9.0;
t3 = time_to_reach(V3, 0, Vs3, R3 * C3);
% 1.4 glass thickness for 10 % internal transmittance
alpha4 = 200.0;
T4 = 0.10;
d4 = time_to_reach(T4, 1, 0, 1.0 / alpha4);
% 1.5 photoconductor: time for the excess density to fall to 1 %
tau5 = 2.0e-6;
t5 = time_to_reach(0.01, 1, 0, tau5);
% 1.6 power resistor on a board: self-heating with a heat source
P6 = 0.5;
Rth6 = 60.0;
Cth6 = 0.5;
Tamb6 = 25.0;
band6 = 1.0;
T6_final = Tamb6 + P6 * Rth6;
tau6 = Rth6 * Cth6;
t6 = time_to_reach(T6_final - band6, Tamb6, T6_final, tau6);
% END solve

book_put('ch01.ex.R1', R1);
book_put('ch01.ex.C1', C1);
book_put('ch01.ex.tau1', tau1);
book_put('ch01.ex.frac2', frac2);
book_put('ch01.ex.R3', R3);
book_put('ch01.ex.C3', C3);
book_put('ch01.ex.Vs3', Vs3);
book_put('ch01.ex.V3', V3);
book_put('ch01.ex.t3', t3);
book_put('ch01.ex.alpha4', alpha4);
book_put('ch01.ex.T4', T4);
book_put('ch01.ex.d4', d4);
book_put('ch01.ex.tau5', tau5);
book_put('ch01.ex.t5', t5);
book_put('ch01.ex.P6', P6);
book_put('ch01.ex.Rth6', Rth6);
book_put('ch01.ex.Cth6', Cth6);
book_put('ch01.ex.Tamb6', Tamb6);
book_put('ch01.ex.band6', band6);
book_put('ch01.ex.T6final', T6_final);
book_put('ch01.ex.tau6', tau6);
book_put('ch01.ex.t6', t6);

% BEGIN solve8
% 1.8 resistance that makes the RLC circuit of WP 1.5 critically damped
L8 = 10e-3;
C8 = 100e-9;
R8 = 2 * sqrt(L8 / C8);
% END solve8
book_put('ch01.ex.L8', L8);
book_put('ch01.ex.C8', C8);
book_put('ch01.ex.R8', R8);

% ---- programming exercises added in S3 -------------------------------------
% (the tests are the book_check lines; bisection is written out where it is used)

% BEGIN ex6
% 1.6 the resistor again, now integrated with RK4 and compared with the exact curve
n6 = 200;                                          % steps over 5 time constants
[t, y] = rk4_fixed(@(t, y) (P6 - (y - Tamb6) / Rth6) / Cth6, 5 * tau6, Tamb6, n6);
err6 = max(abs(y(:, 1) - (T6_final + (Tamb6 - T6_final) * exp(-t / tau6))));
% END ex6
book_check(err6 < 1e-6, 'check failed: err6 < 1e-6');

% BEGIN ex7
% 1.7 Pi theorem as linear algebra: columns dn, g, tau_n, t; rows L M T I Th N
D7 = [-3 -3 0 0; 0 0 0 0; 0 -1 1 1; 0 0 0 0; 0 0 0 0; 0 0 0 0];
rank7 = rank(D7);
groups7 = size(D7, 2) - rank7;
basis7 = null(D7);                                % orthonormal basis of the groups
v_a = [1; -1; -1; 0];                             % dn / (g tau_n)
v_b = [0; 0; -1; 1];                              % t / tau_n
% END ex7
book_check(groups7 == 2 && size(basis7, 2) == 2, 'check failed: groups7 == 2 && size(basis7, 2) == 2');
book_check(~any(D7 * v_a) && ~any(D7 * v_b), 'both dimensionless');
book_check(rank([basis7, v_a, v_b]) == 2, 'and they span the null space');

% BEGIN ex8
% 1.8 critical damping found numerically, then checked with RK4
zeta = @(R) R / 2 * sqrt(C8 / L8);
a = 1; b = 1e4;                                    % bisection on zeta(R) - 1
for k = 1:200
    m = (a + b) / 2;
    if (zeta(a) - 1) * (zeta(m) - 1) <= 0, b = m; else, a = m; end
    if (b - a) / 2 < 1e-12 * max(1, abs(m)), break; end
end
R8_num = (a + b) / 2;
rhs8 = @(t, y) [y(2) / C8, (5 - R8_num * y(2) - y(1)) / L8];
[t, y] = rk4_fixed(rhs8, 20 * sqrt(L8 * C8) * 2 * pi, [0, 0], 20000);
over8 = max(y(:, 1)) / 5 - 1;                      % relative overshoot of v_C
% END ex8
book_check(abs(R8_num / R8 - 1) < 1e-9 && over8 < 1e-9, 'check failed: abs(R8_num / R8 - 1) < 1e-9 && over8 < 1e-9');

% BEGIN ex9
% 1.9 the balance as a test: it passes on the model, and fails without the resistor
R9 = 10e3; C9 = 100e-9; Vs9 = 5.0;
t = linspace(0, 20 * R9 * C9, 20001);
v = Vs9 * (1 - exp(-t / (R9 * C9)));
i = (Vs9 - v) / R9;
E_src = trapz(t, Vs9 * i);
E_cap = 0.5 * C9 * (v(end)^2 - v(1)^2);
res9_ok = (E_src - E_cap - trapz(t, R9 * i.^2)) / E_src;
res9_bad = (E_src - E_cap) / E_src;
% END ex9
book_check(abs(res9_ok) < 1e-6 && res9_bad > 0.4, 'check failed: abs(res9_ok) < 1e-6 && res9_bad > 0.4');

% BEGIN ex12
% 1.12 FDTD with a higher index: does it still reproduce Fresnel?
n12 = 2.0; c12 = 40;
[R12, T12, d12_grid] = fdtd_glass(n12, 0.6 / 20e-6, 1e-6, c12, 20e-6);
RF12 = ((n12 - 1) / (n12 + 1))^2;
err12 = (R12 - RF12) / RF12;
R12b = fdtd_glass(n12, 0.6 / 20e-6, 1e-6, 2 * c12, 20e-6);   % twice the cells
err12b = (R12b - RF12) / RF12;
ratio12 = err12 / err12b;                         % about 4: the grid error dominates
% END ex12
book_check(abs(err12) < 0.05 && ratio12 > 3.5 && ratio12 < 4.5, 'check failed: abs(err12) < 0.05 && ratio12 > 3.5 && ratio12 < 4.5');

book_put('ch01.ex.n6', n6);
book_put('ch01.ex.err6', err6);
book_put('ch01.ex.rank7', rank7);
book_put('ch01.ex.groups7', groups7);
book_put('ch01.ex.R8num', R8_num);
book_put('ch01.ex.R9', R9);
book_put('ch01.ex.res9ok', res9_ok);
book_put('ch01.ex.res9bad', res9_bad);
book_put('ch01.ex.n12', n12);
book_put('ch01.ex.RF12', RF12);
book_put('ch01.ex.R12', R12);
book_put('ch01.ex.err12', err12);
book_put('ch01.ex.err12b', err12b);
book_put('ch01.ex.ratio12', ratio12);

% ---- exercises for the S4 sections (small approximations) -------------------
% 1.13 order of the error of the Maclaurin polynomials of exp
mac = @(x, n) sum(x.^(0:n) ./ factorial(0:n));
p13 = zeros(1, 3);
for n = 1:3
    p13(n) = log2(abs(mac(0.01, n) - exp(0.01)) / abs(mac(0.005, n) - exp(0.005)));
end
% 1.14 diode at 1 mA: largest dV for which dV/r_d is within 10 % of the exact change
V_T = 0.025852; I_b = 1e-3;
err14 = @(dV) abs((dV / (V_T / I_b)) / (I_b * (exp(dV / V_T) - 1)) - 1) - 0.1;   % relative to the exact change
dV14 = min(fzero(err14, [1e-6, 0.02], optimset('TolX', 1e-14)), fzero(@(d) err14(-d), [1e-6, 0.02], optimset('TolX', 1e-14)));
% 1.15 surface temperature at which radiation equals fan convection, and the
% radiation share at 80 degC for a glazed-porcelain (eps 0.92) and a polished-aluminium (0.05) surface
hc15 = 25.0; eps15 = 0.92; eps15b = 0.05; Tinf15 = 21.0; Ts15 = 80.0;
sig = 5.670374419e-8; Ti = Tinf15 + 273.15;
T15 = fzero(@(T) eps15 * sig * (T^4 - Ti^4) - hc15 * (T - Ti), [Ti + 1e-3, Ti + 2000], optimset('TolX', 1e-12)) - 273.15;
qr = @(e) e * sig * ((Ts15 + 273.15)^4 - Ti^4);
s15 = qr(eps15) / (qr(eps15) + hc15 * (Ts15 - Tinf15));
s15b = qr(eps15b) / (qr(eps15b) + hc15 * (Ts15 - Tinf15));
book_check(all(abs(p13 - (2:4)) < 0.05), 'check failed: all(abs(p13 - (2:4)) < 0.05)');
book_put('ch01.ex.pthirteen', p13(3));
book_put('ch01.ex.pthirteena', p13(1));
book_put('ch01.ex.pthirteenb', p13(2));
book_put('ch01.ex.dV14', dV14);
book_put('ch01.ex.T15', T15);
book_put('ch01.ex.hc15', hc15);
book_put('ch01.ex.eps15', eps15);
book_put('ch01.ex.epsb15', eps15b);
book_put('ch01.ex.epspaint15', 0.90);
book_put('ch01.ex.epsanod15', 0.8);
book_put('ch01.ex.Tinf15', Tinf15);
book_put('ch01.ex.Ts15', Ts15);
book_put('ch01.ex.share15', s15);
book_put('ch01.ex.shareb15', s15b);
book_put('ch01.ex.Ib14', I_b);
book_put('ch01.ex.Vs8', 5.0);
book_put('ch01.ex.eps11', 0.92);

% 1.16 steps for (1 - 1/n)^n to be within 0.1 % of exp(-1)
n16 = 1;
while (exp(-1) - (1 - 1 / n16)^n16) / exp(-1) >= 1e-3, n16 = n16 + 1; end
book_put('ch01.ex.n16', n16);
% 1.17 capacitor of WP 1.1 charged from 0 V: CF below 1 % of the PI, in units of tau
book_put('ch01.ex.t17', log(abs(0 - 1) / (0.01 * abs(1))));
% 1.18 time for the peak of the silicon heat pulse to halve
D18 = 148 / (2330 * 712);
book_put('ch01.ex.t18', 3 * (1e-3)^2 / (2 * D18));
% 1.19 odd terms for the box centre to be within 1 uV of 25 V
centre = @(N) sum(4 * 100 ./ ((1:2:2*N-1) * pi) .* exp(-(1:2:2*N-1) * pi / 2) ...
    .* (1 - exp(-(1:2:2*N-1) * pi)) ./ (1 - exp(-2 * (1:2:2*N-1) * pi)) .* sin((1:2:2*N-1) * pi / 2));
n19 = 1;
while abs(centre(n19) - 25) >= 1e-6, n19 = n19 + 1; end
book_put('ch01.ex.n19', n19);
