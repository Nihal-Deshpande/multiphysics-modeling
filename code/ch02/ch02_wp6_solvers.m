% Worked Problem 2.6 -- Direct and iterative solution of a ladder (electrical/thermal).
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'common'));
% BEGIN solve
Ns = [10, 20, 40, 80]; iters = zeros(1, 4); err_direct = zeros(1, 4); err_gs = zeros(1, 4);
for m = 1:4
    N = Ns(m); x = linspace(0, 1, N + 1)'; dx = 1 / N; n = N - 1;
    % direct: tridiagonal Gaussian elimination (Thomas algorithm = LU without the zeros)
    lo = -ones(n - 1, 1); d = 2 * ones(n, 1); up = -ones(n - 1, 1); r = dx^2 * ones(n, 1);
    for i = 2:n
        w = lo(i-1) / d(i-1);
        d(i) = d(i) - w * up(i-1);
        r(i) = r(i) - w * r(i-1);
    end
    u_in = zeros(n, 1); u_in(n) = r(n) / d(n);
    for i = n-1:-1:1
        u_in(i) = (r(i) - up(i) * u_in(i+1)) / d(i);
    end
    u_direct = [0; u_in; 0];
    % iterative: red-black Gauss-Seidel until the residual is below 1e-8
    u = zeros(N + 1, 1); f = ones(N + 1, 1); hist = [];
    while true
        for s = [2, 3]                           % odd nodes, then even nodes (1-based)
            idx = s:2:N;
            u(idx) = 0.5 * (u(idx - 1) + u(idx + 1) + dx^2 * f(idx));
        end
        res = f(2:N) + (u(1:N-1) - 2 * u(2:N) + u(3:N+1)) / dx^2;
        hist(end + 1) = max(abs(res));
        if hist(end) < 1e-8 * max(abs(f)), break; end
    end
    exact = x .* (1 - x) / 2;
    iters(m) = numel(hist);
    err_direct(m) = max(abs(u_direct - exact));
    err_gs(m) = max(abs(u - exact));
    if N == 40, hist40 = hist; end
end
growth = iters(end) / iters(end-1);
rate = (hist40(end) / hist40(10))^(1 / (numel(hist40) - 10));
rho_theory = cos(pi / 40)^2;
% END solve
for m = 1:4
    book_put(sprintf('ch02.solve.iter%d', Ns(m)), iters(m));
end
n_80 = Ns(end) - 1;
book_put('ch02.solve.growth', growth);
book_put('ch02.solve.rate', rate);
book_put('ch02.solve.rhotheory', rho_theory);
book_put('ch02.solve.flopsthomas', 8 * n_80);
book_put('ch02.solve.flopsgs', iters(end) * 4 * n_80);
book_put('ch02.solve.errgs', err_gs(end));
book_check(max(err_direct) < 1e-12 && err_gs(end) < 1e-6, 'ch02_wp6_solvers.m: max(err_direct) < 1e-12 && err_gs(end) < 1e-6');
book_check(growth > 3.5 && growth < 4.5 && abs(rate - rho_theory) < 1e-3, 'ch02_wp6_solvers.m: growth > 3.5 && growth < 4.5 && abs(rate - rho_theory) < 1e-3');
