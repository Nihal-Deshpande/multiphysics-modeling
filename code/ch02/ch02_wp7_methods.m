% Worked Problem 2.7 -- Eight fixed-step methods and an adaptive solver on one filter.
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, '..', 'common'));
% BEGIN given
tau = 1e-3; V_m = 1.0; f_s = 200.0; t_end = 5e-3;
% END given
% BEGIN solve
w = 2 * pi * f_s; wt = w * tau; A = V_m * wt / (1 + wt^2);
exact = @(t) V_m / sqrt(1 + wt^2) * sin(w * t - atan(wt)) + A * exp(-t / tau);
f = @(t, y) (V_m * sin(w * t) - y) / tau;
J = @(t, y) -1 / tau;
methods = {'euler', 'backward_euler', 'heun', 'midpoint', 'crank_nicolson', 'ab2', 'bdf2', 'rk4'};
grids = [25, 50, 100, 200, 400];
err = zeros(numel(methods), numel(grids));
for i = 1:numel(methods)
    for j = 1:numel(grids)
        [t, y] = ode_fixed(methods{i}, f, J, t_end, 0, grids(j));
        err(i, j) = max(abs(y(:, 1) - exact(t)));
    end
end
order = log2(err(:, end-1) ./ err(:, end));
z = -3;
G = [1 + z, 1 + z + z^2/2, 1 + z + z^2/2 + z^3/6 + z^4/24, 1 / (1 - z), (1 + z/2) / (1 - z/2)];
g4 = @(x) 1 + x + x^2/2 + x^3/6 + x^4/24 - 1;
lo = -3; hi = -2;
for it = 1:60
    mid = (lo + hi) / 2;
    if g4(lo) * g4(mid) <= 0
        hi = mid;
    else
        lo = mid;
    end
end
z_rk4 = (lo + hi) / 2;
% Crank-Nicolson is not the average of the forward and backward Euler results
G_avg = @(x) 0.5 * ((1 + x) + 1 / (1 - x));           % mean of the FE and BE results
G_one = [exp(-1), (1 - 0.5) / (1 + 0.5), G_avg(-1)];
lo = -4; hi = -3;                                      % |G_avg| = 1 where G_avg = -1
for it = 1:60
    mid = (lo + hi) / 2;
    if (G_avg(lo) + 1) * (G_avg(mid) + 1) <= 0
        hi = mid;
    else
        lo = mid;
    end
end
z_avg = (lo + hi) / 2;
% BDF of order k: rho(zeta)/sigma(zeta) = sum_j (1 - 1/zeta)^j / j (boundary locus)
theta = linspace(1e-6, pi, 200001);
w_b = 1 - exp(-1i * theta);
alpha_bdf = zeros(1, 6);
for k = 3:6
    zb = zeros(size(theta));
    for j = 1:k
        zb = zb + w_b.^j / j;
    end
    left = real(zb) < 0;
    alpha_bdf(k) = rad2deg(min(atan2(abs(imag(zb(left))), -real(zb(left)))));
end
rho_max = zeros(1, 7);           % root condition of BDF6 and BDF7
for k = 6:7
    c = zeros(1, k + 1);
    for j = 1:k
        c = c + conv(poly(ones(1, j)), [1, zeros(1, k - j)]) / j;
    end
    rho_max(k) = max(abs(roots(c)));
end
tols = [1e-3, 1e-5, 1e-7, 1e-9];
dp = zeros(4, 4);
for i = 1:4
    [ts, ys, nfev, rej] = dp45(f, t_end, 0, tols(i), tols(i));
    dp(i, :) = [nfev, rej, numel(ts) - 1, max(abs(ys(:, 1) - exact(ts)))];
end
% END solve
book_put('ch02.meth.tau', tau);
book_put('ch02.meth.f', f_s);
book_put('ch02.meth.tend', t_end);
for i = 1:numel(methods)
    key = strrep(methods{i}, '_', '');
    book_put(sprintf('ch02.meth.%s.e100', key), err(i, 3));
    book_put(sprintf('ch02.meth.%s.p', key), order(i));
end
gnames = {'euler', 'heun', 'rk4', 'backwardeuler', 'cranknicolson'};
for i = 1:5
    book_put(sprintf('ch02.meth.G.%s', gnames{i}), G(i));
end
book_put('ch02.meth.zrkfour', z_rk4);
book_put('ch02.meth.zrkfourabs', -z_rk4);
onames = {'exp', 'cn', 'avg'};
for i = 1:3
    book_put(sprintf('ch02.meth.Gone.%s', onames{i}), G_one(i));
end
book_put('ch02.meth.zavg', z_avg);
book_put('ch02.meth.Gavgten', G_avg(-10));
book_check(abs(z_avg - (-1 - sqrt(5))) < 1e-12, 'ch02_wp7_methods.m: abs(z_avg - (-1 - sqrt(5))) < 1e-12');
for i = 1:4
    k = sprintf('%d', round(-log10(tols(i))));
    book_put(['ch02.meth.dp.nfev', k], dp(i, 1));
    book_put(['ch02.meth.dp.rej', k], dp(i, 2));
    book_put(['ch02.meth.dp.steps', k], dp(i, 3));
    book_put(['ch02.meth.dp.err', k], dp(i, 4));
end
theory = [1, 1, 2, 2, 2, 2, 2, 4];
book_put('ch02.meth.pdevmax', max(abs(order(:)' ./ theory - 1)));
book_put('ch02.meth.ratioheuncn', err(3, 3) / err(5, 3));
book_put('ch02.meth.ratioabcn', err(6, 3) / err(5, 3));
for k = 3:6
    book_put(sprintf('ch02.meth.alphabdf%d', k), alpha_bdf(k));
end
book_put('ch02.meth.bdfsevenroot', rho_max(7));
book_check(abs(rho_max(6) - 1) < 1e-9 && rho_max(7) - 1 > 1e-9, 'ch02_wp7_methods.m: abs(rho_max(6) - 1) < 1e-9 && rho_max(7) - 1 > 1e-9');
book_put('ch02.meth.dp.costfactor', 100^(1/5));
book_put('ch02.meth.dp.growth', exp(mean(log(dp(2:end, 1) ./ dp(1:end-1, 1)))));
book_put('ch02.meth.dp.rejmax', max(dp(:, 2)));
book_check(abs(order(1) - 1) < 0.1 && abs(order(8) - 4) < 0.2, 'ch02_wp7_methods.m: abs(order(1) - 1) < 0.1 && abs(order(8) - 4) < 0.2');
