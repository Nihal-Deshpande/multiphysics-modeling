function [R, T_int, d_grid] = fdtd_glass(n_r, alpha, lam_0, cells_per_lam, d)
% FDTD_GLASS  1D FDTD (Yee) for a light pulse hitting an absorbing glass half-space.
%   Returns the reflectance, the internal transmittance over d and the
%   thickness actually sampled by the grid. Runs in MATLAB and GNU Octave.
EPS_0 = 8.8541878188e-12;     % vacuum permittivity, F/m
C_0 = 299792458.0;            % speed of light in vacuum, m/s
% BEGIN setup
sigma = alpha * n_r * EPS_0 * C_0;         % conductivity giving alpha, S/m
dx = lam_0 / cells_per_lam;                % cell size, m
dt = dx / C_0;                             % Courant number 1 in air, s
imp_0 = 1 / (EPS_0 * C_0);                 % impedance of free space, ohm
c = cells_per_lam;                         % cells per wavelength
i_src = c; i_m0 = 10 * c; i_g = 25 * c;    % source, air monitor, glass surface
i_m1 = i_g + floor(c / 2);                 % monitor just inside the glass
i_m2 = i_m1 + round(d / dx);               % one thickness d further in
N = 85 * c; n_steps = floor(112.5 * c);    % cells, time steps
eps_r = ones(1, N); eps_r(i_g + 1:end) = n_r^2;
sig = zeros(1, N);  sig(i_g + 1:end) = sigma;
loss = sig * dt ./ (2 * EPS_0 * eps_r);
ce = (1 - loss) ./ (1 + loss);             % E update coefficients
ch = imp_0 ./ eps_r ./ (1 + loss);
t_0 = 7.5 * c; width = 2.0 * c;            % pulse centre and width, steps
% END setup

% BEGIN loop
Ez = zeros(1, N); Hy = zeros(1, N);
P = zeros(n_steps, 3);                     % power flow at the three monitors
mon = [i_m0, i_m1, i_m2] + 1;              % MATLAB indices start at 1
for n = 0:n_steps - 1
    Hy(1:end-1) = Hy(1:end-1) + (Ez(2:end) - Ez(1:end-1)) / imp_0;   % Faraday
    Ez_left = Ez(2);                       % exact absorbing boundary at Courant 1
    Ez(2:end) = ce(2:end) .* Ez(2:end) + ch(2:end) .* (Hy(2:end) - Hy(1:end-1));
    Ez(1) = Ez_left;
    Ez(i_src + 1) = Ez(i_src + 1) + exp(-((n - t_0) / width)^2) * sin(2 * pi * n / c);
    P(n + 1, :) = -Ez(mon) .* 0.5 .* (Hy(mon) + Hy(mon - 1));       % Poynting flux
end
% END loop

% BEGIN measure
n_split = floor(t_0) + (i_g - i_src);      % incident centre reaches the glass
E_inc = sum(P(1:n_split, 1));
E_refl = -sum(P(n_split + 1:end, 1));
R = E_refl / E_inc;                        % reflectance
T_int = sum(P(:, 3)) / sum(P(:, 2));       % internal transmittance over d
d_grid = (i_m2 - i_m1) * dx;               % thickness actually sampled, m
% END measure
end
