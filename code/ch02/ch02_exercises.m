% Chapter 2 exercises -- givens and answers (answers go to Appendix A)
% Runs in MATLAB and GNU Octave.
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'common'));

% Exercise 2.3: Euler on the mug of Worked Problem 1.2, ten steps per time constant
m = 0.30; c_p = 4190.0;  % c_p: water at 70 degC, Appendix B (Cengel Table A-9)
 h = 10.0; A = 0.035; T_0 = 85.0; T_inf = 21.0;
tau = m * c_p / (h * A);                                  % s
[t, y] = euler_fixed(@(t, y) -(y - T_inf) / tau, tau, T_0, 10);
T_exact = T_inf + (T_0 - T_inf) * exp(-1);
err3 = y(end, 1) - T_exact;                               % K, at t = tau
book_put('ch02.ex.tau3', tau);
book_put('ch02.ex.err3', err3);

% Exercise 2.4: an error of err4 at step dt; error at dt/4 for first and second order
err4 = 2.0e-3;
book_put('ch02.ex.errgiven4', err4);
book_put('ch02.ex.first4', err4 / 4);
book_put('ch02.ex.second4', err4 / 16);

% Exercise 2.5: intervals for a relative error of 1e-6 in Worked Problem 2.2
V_s = 5.0; R = 10e3; C = 100e-9;
tauRC = R * C;
E_ex = 0.5 * C * V_s^2 * (1 - exp(-20));
rel_err = @(N) abs(trapz(linspace(0, 10 * tauRC, N + 1), ...
    R * (V_s / R * exp(-linspace(0, 10 * tauRC, N + 1) / tauRC)).^2) - E_ex) / E_ex;
N5 = ceil(640 * sqrt(rel_err(640) / 1e-6));               % from err ~ 1/N^2
book_put('ch02.ex.N5', N5);
book_put('ch02.ex.err5', rel_err(N5));
book_check(rel_err(N5) <= 1e-6 && 1e-6 < rel_err(N5 - 50), 'ch02_exercises.m: rel_err(N5) <= 1e-6 && 1e-6 < rel_err(N5 - 50)');

% Exercise 2.4 (second part): the order from three runs, without the exact heat
heat = @(N) trapz(linspace(0, 10 * tauRC, N + 1), ...
    R * (V_s / R * exp(-linspace(0, 10 * tauRC, N + 1) / tauRC)).^2);
S4 = [heat(40), heat(80), heat(160)];
p4three = log2((S4(1) - S4(2)) / (S4(2) - S4(3)));
est4 = abs(S4(3) - S4(2)) / (2^2 - 1);                   % error estimate of S_160, p = 2
true4 = abs(S4(3) - E_ex);
book_put('ch02.ex.pthree4', p4three);
book_put('ch02.ex.est4', est4 / E_ex);
book_put('ch02.ex.true4', true4 / E_ex);
book_check(abs(p4three - 2) < 0.05 && abs(est4 / true4 - 1) < 0.1, 'ch02_exercises.m: abs(p4three - 2) < 0.05 && abs(est4 / true4 - 1) < 0.1');

% Exercise 2.8: Euler steps per period that keep LC energy growth below 1 % in 5 periods
n8 = 100;
while (1 + (2 * pi / n8)^2)^(5 * n8) > 1.01
    n8 = n8 + 1;
end
book_put('ch02.ex.n8', n8);

% Exercise 2.11: plate with top AND bottom edges hot: centre by superposition
T_c = 20; T_h = 100;                     % cold sides and hot edges, degC
T_centre11 = T_c + (T_h - T_c) / 2;      % two plates, each giving half the rise
x11 = linspace(0, 1, 41);                       % plate of unit side, 41 x 41 nodes
[X11, Y11] = meshgrid(x11, x11);
top = zeros(size(X11));
for n = 1:2:99                                  % hot top edge
    top = top + 4 / (n * pi) * sin(n * pi * X11) .* sinh(n * pi * Y11) / sinh(n * pi);
end
both = T_c + (T_h - T_c) * (top + flipud(top));  % add a hot bottom edge
book_check(abs(both(21, 21) - T_centre11) < 1e-6, 'ch02_exercises.m: abs(both(21, 21) - T_centre11) < 1e-6');
book_put('ch02.ex.Tcentre11', T_centre11);

% ---- programming exercises added in S3 -------------------------------------
% (the tests are the book_check lines)

% BEGIN more
% 2.1 machine epsilon by halving
e = 1;
while 1 + e / 2 ~= 1
    e = e / 2;
end
eps1 = e;
% 2.6 midpoint method on the RC circuit (tau = 1): observed order
Ns = [20, 40, 80, 160]; err_m = zeros(1, 4);
for k = 1:4
    dt = 5 / Ns(k); t = linspace(0, 5, Ns(k) + 1)'; y = zeros(Ns(k) + 1, 1);
    for n = 1:Ns(k)
        y_half = y(n) + dt / 2 * (1 - y(n));
        y(n + 1) = y(n) + dt * (1 - y_half);
    end
    err_m(k) = max(abs(y - (1 - exp(-t))));
end
p6 = log2(err_m(3) / err_m(4));
% 2.7 the order test finds a bug: y' = cos t, Euler correct and with t never advanced
err_g = zeros(1, 4); err_b = zeros(1, 4);
for k = 1:4
    dt = 3 / Ns(k); t = linspace(0, 3, Ns(k) + 1)';
    yg = zeros(Ns(k) + 1, 1); yb = yg;
    for n = 1:Ns(k)
        yg(n + 1) = yg(n) + dt * cos(t(n));
        yb(n + 1) = yb(n) + dt * cos(0);            % BUG: should be t(n)
    end
    err_g(k) = max(abs(yg - sin(t))); err_b(k) = max(abs(yb - sin(t)));
end
p7_good = log2(err_g(3) / err_g(4));
p7_bug = log2(err_b(3) / err_b(4));
% 2.9 index convention on a 4 x 3 grid
[X, Y] = meshgrid(0:3, 0:2);
U = X + 10 * Y;
U9 = U(3, 4);
% 2.10 five-point Laplacian of x^2 + y^2
xg = linspace(-1, 1, 21); hg = xg(2) - xg(1);
[X, Y] = meshgrid(xg, xg); U = X.^2 + Y.^2;
L = (U(2:end-1, 3:end) + U(2:end-1, 1:end-2) + U(3:end, 2:end-1) ...
     + U(1:end-2, 2:end-1) - 4 * U(2:end-1, 2:end-1)) / hg^2;
lap10 = mean(L(:));
% 2.12 fraction of a Gaussian beam's power inside the radius w
r = linspace(0, 1, 2001);                          % r / w
frac12 = trapz(r, 4 * r .* exp(-2 * r.^2));
% 2.13 luminance of two colour maps: grey is monotonic, jet is not
xc = linspace(0, 1, 256)';
ramp = @(c) min(max(1.5 - abs(4 * xc - c), 0), 1);
jet13 = [ramp(3), ramp(2), ramp(1)];
lin = @(c) (c <= 0.04045) .* c / 12.92 + (c > 0.04045) .* ((c + 0.055) / 1.055).^2.4;
lum = @(rgb) lin(rgb) * [0.2126; 0.7152; 0.0722];
Y_grey13 = lum([xc, xc, xc]);
Y_jet13 = lum(jet13);
[Ypeak13, ip] = max(Y_jet13); xpeak13 = xc(ip);
% 2.14 ladder of 10 segments with a Robin end (R_b = one segment, to 0 V)
N = 10; A = zeros(N + 1); b = zeros(N + 1, 1);
chi_left14 = 1;                                      % V
A(1, 1) = 1; b(1) = chi_left14;                      % Dirichlet at node 0
for k = 2:N
    A(k, k - 1:k + 1) = [1, -2, 1];                % KCL at interior nodes
end
A(N + 1, N:N + 1) = [1, -2];                       % Robin: R_b = 1 segment, to 0 V
u = A \ b;
uN14 = u(end);
% END more
book_check(eps1 == eps, 'ch02_exercises.m: eps1 == eps');
book_check(abs(p6 - 2) < 0.05 && abs(p7_good - 1) < 0.05 && abs(p7_bug) < 0.1, 'ch02_exercises.m: abs(p6 - 2) < 0.05 && abs(p7_good - 1) < 0.05 && abs(p7_bug) < 0.1');
book_check(U9 == 23 && abs(lap10 - 4) < 1e-9 && abs(frac12 - (1 - exp(-2))) < 1e-6, 'ch02_exercises.m: U9 == 23 && abs(lap10 - 4) < 1e-9 && abs(frac12 - (1 - exp(-2))) < 1e-6');
book_check(all(diff(Y_grey13) > 0) && ~all(diff(Y_jet13) > 0), 'ch02_exercises.m: all(diff(Y_grey13) > 0) && ~all(diff(Y_jet13) > 0)');
book_check(abs(uN14 - 1 / 11) < 1e-12, 'ch02_exercises.m: abs(uN14 - 1 / 11) < 1e-12');

book_put('ch02.ex.eps1', eps1);
book_put('ch02.ex.p6', p6);
book_put('ch02.ex.pgood7', p7_good);
book_put('ch02.ex.pbug7', p7_bug);
book_put('ch02.ex.U9', U9);
book_put('ch02.ex.lap10', lap10);
book_put('ch02.ex.frac12', frac12);
book_put('ch02.ex.xpeak13', xpeak13);
book_put('ch02.ex.Ypeak13', Ypeak13);
book_put('ch02.ex.uleft14', chi_left14);
book_put('ch02.ex.uN14', uN14);

% ---- exercises for the S4 sections ------------------------------------------
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'ch01'));
% 2.15 central difference of sin at x = 0.5
cd15 = @(f, x, dx) (f(x + dx) - f(x - dx)) ./ (2 * dx);
dxs = 0.1 ./ 2.^(0:3);
e15 = abs(cd15(@sin, 0.5, dxs) - cos(0.5));
p15 = log2(e15(end-1) / e15(end));
% 2.16 best step for the central difference of cos at x = 1
steps = 10.^(-1:-0.25:-14);
[~, k16] = min(abs(cd15(@cos, 1.0, steps) + sin(1.0)));
dx16 = steps(k16);
% 2.17 spherical capacitor, a = 1 mm, b = 2 mm, vacuum
EPS_0 = 8.8541878188e-12; a17 = 1e-3; b17 = 2e-3;
C17_exact = 4 * pi * EPS_0 / (1 / a17 - 1 / b17);
Ns17 = [10, 20, 40]; e17 = zeros(1, 3);
for k = 1:3
    N = Ns17(k); r = linspace(a17, b17, N + 1)'; dr = r(2) - r(1);
    w = (0.5 * (r(1:end-1) + r(2:end))).^2;
    A17 = zeros(N + 1); rhs = zeros(N + 1, 1);
    A17(1, 1) = 1; rhs(1) = 1; A17(N+1, N+1) = 1;
    for i = 2:N
        A17(i, i-1:i+1) = [w(i-1), -(w(i-1) + w(i)), w(i)];
    end
    phi = A17 \ rhs;
    e17(k) = abs(4 * pi * EPS_0 * w(1) * (phi(1) - phi(2)) / dr / C17_exact - 1);
end
p17 = log2(e17(end-1) / e17(end));
% 2.18 heater plate: right face at Bi = 1
L18 = 10e-3; k18 = 36; qV18 = 1e7; Bi = 1; h18 = Bi * k18 / L18;
c1 = (qV18 * L18 * (1 + Bi / 2) - h18 * 0) / (k18 * (1 + Bi));
T18 = 20 + c1 * L18 - qV18 / (2 * k18) * L18^2;
% 2.19 the mug with RK4 to 0.05 K over five time constants
f19 = @(t, y) -(y - T_inf) / tau;
n_try = 5; n19 = 0;
while true                                     % trial, prediction, then refinement
    [t, y] = rk4_fixed(f19, 5 * tau, T_0, n_try);
    e19 = max(abs(y(:, 1) - (T_inf + (T_0 - T_inf) * exp(-t / tau))));
    if n19 == 0                                % first pass: predict from the trial
        n19 = ceil(5 * (e19 / 0.05)^(1 / 4)); n_try = n19;
    elseif e19 <= 0.05
        break
    else
        n19 = ceil(1.25 * n19); n_try = n19;
    end
end
% 2.20 plain Gauss-Seidel (one node at a time) on the ladder, N = 40
N20 = 40; dx20 = 1 / N20; u20 = zeros(N20 + 1, 1); n20 = 0;
while true
    n20 = n20 + 1;
    for i = 2:N20
        u20(i) = 0.5 * (u20(i-1) + u20(i+1) + dx20^2);
    end
    res = 1 + (u20(1:end-2) - 2 * u20(2:end-1) + u20(3:end)) / dx20^2;
    if max(abs(res)) < 1e-8, break; end
end
book_check(abs(p15 - 2) < 0.05 && abs(p17 - 2) < 0.05 && e17(end) < 1e-3, 'ch02_exercises.m: abs(p15 - 2) < 0.05 && abs(p17 - 2) < 0.05 && e17(end) < 1e-3');
book_put('ch02.ex.p15', p15);
book_put('ch02.ex.dx16', dx16);
book_put('ch02.ex.a17', a17);
book_put('ch02.ex.b17', b17);
book_put('ch02.ex.C17', C17_exact);
book_put('ch02.ex.err17', e17(end));
book_put('ch02.ex.p17', p17);
book_put('ch02.ex.T18', T18);
book_put('ch02.ex.n19', n19);
book_put('ch02.ex.n20', n20);

% 2.22 largest stable step of RK4 for a filter with tau = 1 ms (bisection on |G| = 1)
G = @(z) 1 + z + z.^2 / 2 + z.^3 / 6 + z.^4 / 24;
tau22 = 1e-3;                                      % s
a = -10; b = -1e-9;
for it = 1:200
    m = (a + b) / 2;
    if abs(G(m)) > 1, a = m; else, b = m; end
end
book_put('ch02.ex.dt22', -(a + b) / 2 * tau22);
book_put('ch02.ex.tau22', tau22);
% mean of the forward and backward Euler results: |G| = 1 at z = -1 - sqrt(5)
Gavg = @(z) ((1 + z) + 1 ./ (1 - z)) / 2;
a = -10; b = -1e-9;
for it = 1:200
    m = (a + b) / 2;
    if abs(Gavg(m)) > 1, a = m; else, b = m; end
end
z22avg = (a + b) / 2;
book_check(abs(z22avg - (-1 - sqrt(5))) < 1e-9, 'ch02_exercises.m: abs(z22avg - (-1 - sqrt(5))) < 1e-9');
book_put('ch02.ex.zavg22', z22avg);
% 2.23 z = -10: steps until |y| < 1e-3 for Crank-Nicolson and backward Euler
Gcn = (1 - 5) / (1 + 5); Gbe = 1 / 11;
book_put('ch02.ex.Gcn23', Gcn);
book_put('ch02.ex.Gbe23', Gbe);
book_put('ch02.ex.ncn23', ceil(log(1e-3) / log(abs(Gcn))));
book_put('ch02.ex.nbe23', ceil(log(1e-3) / log(abs(Gbe))));
% 2.24 FTCS: growth of the fastest grid mode per step at r = 0.6
book_put('ch02.ex.g24', abs(1 - 4 * 0.6));
% 2.25 AB2 stability limit on the negative real axis, by bisection
a = -2; b = -1e-6;
for it = 1:200
    m = (a + b) / 2;
    if max(abs(roots([1, -(1 + 1.5 * m), 0.5 * m]))) > 1, a = m; else, b = m; end
end
book_put('ch02.ex.z25', (a + b) / 2);
