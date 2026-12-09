% Section 1.8 -- The glass problem from Maxwell's equations: 1D FDTD (optical)
% Runs in MATLAB and GNU Octave (numbers only; the figure is drawn in Python).
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'common'));

% BEGIN given
lam_0 = 1.0e-6;               % centre wavelength of the pulse, m
n_r = 1.50;                   % refractive index of the glass
alpha_d = 0.60;               % absorption times thickness, as in WP 1.3
d = 20 * lam_0;               % simulated thickness, m
grids = [20, 40, 80];         % cells per vacuum wavelength
% END given

% BEGIN study
alpha = alpha_d / d;
R_F = ((n_r - 1) / (n_r + 1))^2;               % Fresnel
err_R = zeros(1, 3); err_T = zeros(1, 3);
for k = 1:3
    [R, T_int, d_grid] = fdtd_glass(n_r, alpha, lam_0, grids(k), d);
    err_R(k) = (R - R_F) / R_F;
    err_T(k) = (T_int - exp(-alpha * d_grid)) / exp(-alpha * d_grid);
end
order_R = log2(err_R(2) / err_R(3));           % observed order of accuracy
c_fine = grids(end);
updates = 2 * (85 * c_fine) * floor(112.5 * c_fine);   % E and H updates on the finest grid
% END study

book_put('ch01.fdtd.lam', lam_0);
book_put('ch01.fdtd.d', d);
book_put('ch01.fdtd.alpha', alpha);
book_put('ch01.fdtd.sigma', alpha * n_r * 8.8541878188e-12 * 299792458.0);
book_put('ch01.fdtd.RF', R_F);
book_put('ch01.fdtd.Tintexact', exp(-alpha_d));
for k = 1:3
    c = grids(k);
    book_put(sprintf('ch01.fdtd.c%d', c), c);
    book_put(sprintf('ch01.fdtd.R%d', c), R_F * (1 + err_R(k)));
    book_put(sprintf('ch01.fdtd.errR%d', c), err_R(k));
    book_put(sprintf('ch01.fdtd.errT%d', c), err_T(k));
end
book_put('ch01.fdtd.order', order_R);
book_put('ch01.fdtd.ordercoarse', log2(err_R(1) / err_R(2)));
book_put('ch01.fdtd.cmat20', grids(1) / n_r);
book_put('ch01.fdtd.updates', updates);

% validation: on the finest grid FDTD must reproduce Fresnel and Beer-Lambert
book_check(abs(err_R(end)) < 0.01, 'FDTD reflectance differs from Fresnel');
book_check(abs(err_T(end)) < 0.01, 'FDTD transmittance differs from Beer-Lambert');
