% Worked Problem 2.4 -- Four fields on 2D grids: heatmaps, contours and checks
% Runs in MATLAB and GNU Octave. (The figure is drawn by the Python twin.)
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'common'));

% BEGIN given
eps_0 = 8.8541878188e-12;  % vacuum permittivity, F/m (CODATA 2022)
k_B = 1.380649e-23;        % Boltzmann constant (exact), J/K
e = 1.602176634e-19;       % elementary charge (exact), C
h_P = 6.62607015e-34;      % Planck constant (exact), J s
c_0 = 299792458.0;         % speed of light in vacuum (exact), m/s
% (a) electrical: two parallel line charges +rho_l at x = -d, -rho_l at x = +d
rho_l = 1e-9;              % line charge density, C/m
d = 10e-3;                 % half the spacing, m
L_box = 30e-3;             % grid covers -L_box..L_box in x and y, m
y_p = 15e-3;               % probe point (0, y_p), m
% (b) thermal: square plate, top edge hot, other three edges at T_c
W = 0.1;                   % side, m
T_h = 100.0;               % top edge, degC
T_c = 20.0;                % other edges, degC
% (c) optical: Gaussian beam in air
lam_0 = 1e-6;              % wavelength, m
w_0 = 20e-6;               % waist radius, m
P = 1e-3;                  % beam power, W
n_beam = 401;              % radial points for the power integral
% (d) semiconductor: thin p-type silicon wafer, light absorbed in a small spot
N_A = 1e21;                % acceptor density, 1/m^3 (1e15 cm^-3)
mu_n = 0.14;               % electron mobility, m^2/(V s) (Appendix B)
T_K = 300.0;               % temperature, K
tau_n = 100e-6;            % electron (minority-carrier) lifetime, s
d_w = 50e-6;               % wafer thickness, m
P_abs = 10e-6;             % optical power absorbed in the spot, W
lam_s = 1064e-9;           % wavelength of the light, m
% END given

% BEGIN electric
potential = @(X, Y) rho_l / (2 * pi * eps_0) * log(hypot(X - d, Y) ./ hypot(X + d, Y));

E_exact = 2 * rho_l / (2 * pi * eps_0) * d / (d^2 + y_p^2);   % E_x at probe, V/m
n_list = [61, 121, 241];                                 % dx = 1, 0.5, 0.25 mm
errs_E = zeros(size(n_list));
for k = 1:numel(n_list)
    n = n_list(k);
    [x, y, X, Y] = grid2d(-L_box, L_box, -L_box, L_box, n, n);
    phi = potential(X, Y);
    dx = x(2) - x(1);
    i = (n + 1) / 2;                                     % column of x = 0
    j = round((y_p + L_box) / dx) + 1;                    % row of y = y_p
    E_x = -(phi(j, i + 1) - phi(j, i - 1)) / (2 * dx);    % central difference
    errs_E(k) = abs(E_x - E_exact) / E_exact;
end
p_E = log2(errs_E(1:end-1) ./ errs_E(2:end));
% END electric

% BEGIN thermal
X = W / 2; Y = W / 2; theta = 0;                         % centre of the plate
for n = 1:2:199                                          % odd terms only
    k = n * pi / W;
    s_n = exp(k * (Y - W)) * (1 - exp(-2 * k * Y)) / (1 - exp(-2 * n * pi));
    theta = theta + 4 / (n * pi) * sin(k * X) * s_n;     % s_n = sinh(kY)/sinh(kW)
end
T_centre = T_c + (T_h - T_c) * theta;
T_centre_exact = T_c + (T_h - T_c) / 4;                  % by superposition
% END thermal

% BEGIN optical
z_R = pi * w_0^2 / lam_0;                                % Rayleigh range, m
z_list = [0, 2 * z_R];
errs_P = zeros(size(z_list));
for k = 1:2
    w = w_0 * sqrt(1 + (z_list(k) / z_R)^2);
    r = linspace(0, 4 * w, n_beam);
    I = 2 * P / (pi * w^2) * exp(-2 * r.^2 / w^2);       % irradiance, W/m^2
    P_num = trapz(r, I .* 2 * pi .* r);                  % power through the plane
    errs_P(k) = abs(P_num - P) / P;
end
% END optical

% BEGIN semiconductor
D_n = k_B * T_K / e * mu_n;                              % Einstein relation, m^2/s
L_n = sqrt(D_n * tau_n);                                 % diffusion length, m
Gamma = P_abs * lam_s / (h_P * c_0);                     % pairs generated per second, 1/s
excess = @(r) Gamma / (2 * pi * D_n * d_w) * besselk(0, r / L_n);   % 1/m^3
% (i) carrier balance: recombination over the whole wafer equals generation
r = linspace(0, 30 * L_n, 30001);
integrand = zeros(size(r));
integrand(2:end) = excess(r(2:end)) / tau_n * 2 * pi .* r(2:end) * d_w;   % r K_0 -> 0 at r = 0
bal_err = abs(trapz(r, integrand) - Gamma) / Gamma;
% (ii) the five-point Laplacian of the gridded field at (L_n, 0) against dn / L_n^2
m_list = [10, 20, 40];                                   % nodes per diffusion length
errs_S = zeros(size(m_list));
for k = 1:3
    h_g = L_n / m_list(k);
    [Xg, Yg] = meshgrid(L_n + h_g * [-1, 0, 1], h_g * [-1, 0, 1]);
    U = excess(hypot(Xg, Yg));
    lap = (U(2, 3) + U(2, 1) + U(3, 2) + U(1, 2) - 4 * U(2, 2)) / h_g^2;
    errs_S(k) = abs(lap - U(2, 2) / L_n^2) / (U(2, 2) / L_n^2);
end
p_S = log2(errs_S(end-1) / errs_S(end));
dn_Ln = excess(L_n);
% END semiconductor

book_put('ch02.field.epszero', eps_0);
book_put('ch02.field.rhol', rho_l);
book_put('ch02.field.d', d);
book_put('ch02.field.L', L_box);
for k = 1:3
    book_put(sprintf('ch02.field.dx%d', n_list(k)), 2 * L_box / (n_list(k) - 1));
end
book_put('ch02.field.yp', y_p);
book_put('ch02.field.Eexact', E_exact);
for k = 1:numel(n_list)
    book_put(sprintf('ch02.field.errE%d', n_list(k)), errs_E(k));
end
book_put('ch02.field.pE', p_E(end));
book_put('ch02.field.W', W);
book_put('ch02.field.Th', T_h);
book_put('ch02.field.Tc', T_c);
book_put('ch02.field.Tcentre', T_centre);
book_put('ch02.field.Tcentreexact', T_centre_exact);
book_put('ch02.field.lam', lam_0);
book_put('ch02.field.wzero', w_0);
book_put('ch02.field.P', P);
book_put('ch02.field.zR', z_R);
book_put('ch02.field.errPzero', errs_P(1));
book_put('ch02.field.errPtwo', errs_P(2));
book_put('ch02.field.nbeam', n_beam);
book_put('ch02.field.NA', N_A);
book_put('ch02.field.NAcm', N_A * 1e-6);
book_put('ch02.field.mun', mu_n);
book_put('ch02.field.T', T_K);
book_put('ch02.field.taun', tau_n);
book_put('ch02.field.dw', d_w);
book_put('ch02.field.Pabs', P_abs);
book_put('ch02.field.lams', lam_s);
book_put('ch02.field.Dn', D_n);
book_put('ch02.field.Ln', L_n);
book_put('ch02.field.dwoverLn', d_w / L_n);
book_put('ch02.field.Gamma', Gamma);
book_put('ch02.field.dnLn', dn_Ln);
book_put('ch02.field.inj', dn_Ln / N_A);
book_put('ch02.field.balerr', bal_err);
for k = 1:3
    book_put(sprintf('ch02.field.errS%d', m_list(k)), errs_S(k));
end
book_put('ch02.field.pS', p_S);
book_check(abs(p_E(end) - 2) < 0.05, 'ch02_wp4_fields.m: abs(p_E(end) - 2) < 0.05');
book_check(abs(T_centre - T_centre_exact) < 1e-9, 'ch02_wp4_fields.m: abs(T_centre - T_centre_exact) < 1e-9');
book_check(max(errs_P) < 1e-4, 'ch02_wp4_fields.m: max(errs_P) < 1e-4');
book_check(bal_err < 1e-5 && abs(p_S - 2) < 0.05, 'ch02_wp4_fields.m: bal_err < 1e-5 && abs(p_S - 2) < 0.05');
book_check(dn_Ln / N_A < 0.1 && d_w / L_n < 0.1, 'ch02_wp4_fields.m: dn_Ln / N_A < 0.1 && d_w / L_n < 0.1');
