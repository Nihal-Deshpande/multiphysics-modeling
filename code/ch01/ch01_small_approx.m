% Section 1.8 -- Small approximations: what a model leaves out, and when it may.
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'common'));
% BEGIN taylor
mac = @(x, n) sum((-x).^(0:n) ./ factorial(0:n));   % n-th order Maclaurin of exp(-x)
xs = [0.1, 0.5, 1.0]; ns = [1, 2, 3]; tab = zeros(3);
for i = 1:3
    for j = 1:3
        tab(i, j) = abs(mac(xs(j), ns(i)) - exp(-xs(j))) / exp(-xs(j));
    end
end
% END taylor
% BEGIN limits
tol = 0.10;
opts = optimset('TolX', 1e-14);
x_lin = fzero(@(x) x / (1 - exp(-x)) - 1 - tol, [1e-6, 1], opts);
x_exp = fzero(@(x) 1 - x / (exp(x) - 1) - tol, [1e-6, 1], opts);
ratio = @(u) ((1 + u)^4 - 1) / (4 * u);
u_rad = fzero(@(u) 1 - 1 / ratio(u) - tol, [1e-6, 1], opts);
x_dio = min(x_lin, x_exp);   % diode: the negative side binds
% END limits
tau_rc = 10e3 * 100e-9; T_inf = 21 + 273.15; dT_mug = 85 - 21; alpha_d = 200 * 3e-3;
T_dio = 300; V_T = 1.380649e-23 * T_dio / 1.602176634e-19;
book_put('ch01.small.tol', tol);
for i = 1:3
    for j = 1:3
        book_put(sprintf('ch01.small.e%dx%d', ns(i), j - 1), tab(i, j));
    end
end
book_put('ch01.small.xlin', x_lin);
book_put('ch01.small.xexp', x_exp);
book_put('ch01.small.trc', x_lin * tau_rc);
book_put('ch01.small.urad', u_rad);
book_put('ch01.small.dTrad', u_rad * T_inf);
book_put('ch01.small.dTmug', dT_mug);
book_put('ch01.small.radmug', 1 - 1 / ratio(dT_mug / T_inf));
book_put('ch01.small.alphad', alpha_d);
book_put('ch01.small.thinerr', alpha_d / (1 - exp(-alpha_d)) - 1);
book_put('ch01.small.dthin', x_lin / 200);
book_put('ch01.small.T', T_dio);
book_put('ch01.small.VT', V_T);
book_put('ch01.small.dv', x_dio * V_T);
