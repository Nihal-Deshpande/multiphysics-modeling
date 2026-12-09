% Worked Problem 1.4 -- Excess carriers in a silicon photoconductor (semiconductor)
% Runs in MATLAB and GNU Octave.
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'common'));

% BEGIN given
N_A = 1.0e21;     % acceptor density (p-type), 1/m^3 (= 1e15 cm^-3)
g = 1.0e25;       % optical generation rate, 1/(m^3 s)
tau_n = 1.0e-6;   % excess-carrier (minority-electron) lifetime, s
mu_n = 0.14;      % electron mobility, m^2/(V s) (Appendix B, undoped limit)
mu_p = 0.045;     % hole mobility, m^2/(V s) (Appendix B, undoped limit)
ell = 5.0e-3;     % bar length between the contacts, m
w = 1.0e-3;       % bar width, m
H = 0.10e-3;      % bar thickness, m
V_b = 2.5;        % bias voltage, V
T = 300.0;        % bar temperature, K
lam_0 = 1064e-9;  % vacuum wavelength of the light, m
lam_tab = [1060e-9, 1070e-9];   % tabulated wavelengths around lam_0, m (Green 2008)
alpha_tab = [11.1e2, 8.0e2];    % absorption coefficient of Si at 300 K, 1/m (Green 2008)
n_tab = [3.551, 3.548];         % refractive index of Si at 300 K (Green 2008)
alpha = exp(interp1(lam_tab, log(alpha_tab), lam_0));   % linear in ln(alpha), 1/m
n_r = interp1(lam_tab, n_tab, lam_0);         % linear interpolation to lam_0
E_g = 1.12;       % band gap of Si at 300 K, eV (Appendix B)
e = 1.602176634e-19;  % elementary charge, C (exact in SI)
k_B = 1.380649e-23;   % Boltzmann constant, J/K (exact in SI)
h_P = 6.62607015e-34; % Planck constant, J s (exact in SI)
c_0 = 299792458.0;    % speed of light in vacuum, m/s (exact in SI)
% END given

% BEGIN solve
dn_ss = g * tau_n;                             % steady excess density, 1/m^3
dn_tau = first_order_response(tau_n, 0, dn_ss, tau_n);
t_on99 = time_to_reach(0.99 * dn_ss, 0, dn_ss, tau_n);
t_off10 = time_to_reach(0.10 * dn_ss, dn_ss, 0, tau_n);
d_sigma = e * (mu_n + mu_p) * dn_ss;           % extra conductivity, S/m
d_G = d_sigma * w * H / ell;                   % extra conductance, S
I_ph = d_G * V_b;                              % photocurrent, A

% dark state: holes from the acceptors carry the current
sigma_0 = e * mu_p * N_A;                      % dark conductivity, S/m
G_0 = sigma_0 * w * H / ell;                   % dark conductance, S
I_0 = G_0 * V_b;                               % dark current, A

% validity of the uniform model (assumptions A1, A2)
inj = dn_ss / N_A;                             % injection level, low if << 1
V_T = k_B * T / e;                             % thermal voltage, V
D_n = mu_n * V_T;                              % electron diffusion coefficient (Einstein), m^2/s
L_n = sqrt(D_n * tau_n);                       % diffusion length, m
E_field = V_b / ell;                           % field along the bar, V/m
L_E = mu_n * E_field * tau_n;                  % drift length, m
% steady drift-diffusion of the minority electrons with ohmic ends (dn = 0):
% D_n dn'' - mu_n E dn' - dn/tau_n + g = 0 on 0 < x < ell; dn/(g tau_n) = 1 + a1 e^{m1 (x-ell)} + a2 e^{m2 x}
v_d = mu_n * E_field;                          % drift velocity, m/s
root = sqrt(v_d^2 + 4.0 * D_n / tau_n);
m1 = (v_d + root) / (2.0 * D_n);               % positive root, 1/m
m2 = (v_d - root) / (2.0 * D_n);               % negative root, 1/m
q1 = exp(-m1 * ell);  q2 = exp(m2 * ell);      % both tiny: stable form
M = [q1, 1.0; 1.0, q2];
a = M \ [-1.0; -1.0];
a1 = a(1);  a2 = a(2);
mean_ratio = 1.0 + a1 * (1.0 - q1) / (m1 * ell) + a2 * (q2 - 1.0) / (m2 * ell);
% surfaces (all four faces): 1/tau_eff = 1/tau_n + 2 S/H + 2 S/w
S_max = (1.0 / 0.95 - 1.0) / (tau_n * (2.0 / H + 2.0 / w));  % m/s

% light that produces g (the optical-semiconductor bridge)
lam_g = h_P * c_0 / (E_g * e);                 % absorption edge of Si, m
R_F = ((n_r - 1.0) / (n_r + 1.0))^2;           % reflectance of the bare top face
absorbed = 1.0 - exp(-alpha * H);              % fraction of the entering light absorbed in H
photon = h_P * c_0 / lam_0;                    % photon energy, J
P_opt = g * H * ell * w * photon / ((1.0 - R_F) * absorbed);  % optical power on the top face, W

% carrier count check after switch-off: all stored carriers recombine
N_pts = 30001;
n_end = 30;
Vol = ell * w * H;                             % bar volume, m^3
t = linspace(0, n_end * tau_n, N_pts);
dn = first_order_response(t, dn_ss, 0, tau_n);
N_recomb = trapz(t, dn / tau_n) * Vol;         % recombined carriers
N_stored = dn_ss * Vol;
balance = (N_recomb - N_stored) / N_stored;
% END solve

% self-heating (A5): Joule heating by the dark current and absorbed light, both end as heat
P_dark = I_0 * V_b;
P_abs = P_opt * (1.0 - R_F) * absorbed;
R_sink = 10.0;                                 % assumed bar-to-heat-sink resistance, K/W
dT_self = (P_dark + P_abs) * R_sink;
tc_I0 = -2.2 / T;                              % mu_p ~ T^-2.2, 1/K
drift_frac = abs(tc_I0) * I_0 * 1.0 / I_ph;
% ionised-impurity scattering at N_A (A4): Masetti et al. 1983
N_cm = N_A * 1e-6;
mas = @(mmin, mmax, Cr, a) (mmin + (mmax - mmin) / (1.0 + (N_cm / Cr)^a)) / mmax;
red_p = 1.0 - mas(44.9, 470.5, 2.23e17, 0.719);
red_n = 1.0 - mas(68.5, 1414.0, 9.20e16, 0.711);
% passivating film on the top face (A3)
n_ox = 1.45; d_ox = 20e-9;
r1 = (1.0 - n_ox) / (1.0 + n_ox); r2 = (n_ox - n_r) / (n_ox + n_r);
ph = exp(-2i * 2 * pi * n_ox * d_ox / lam_0);
R_film = abs((r1 + r2 * ph) / (1.0 + r1 * r2 * ph))^2;
dR_film = abs(R_film - R_F) / R_F;
book_put('ch01.pc.NA', N_A);
book_put('ch01.pc.NAcm', N_A * 1e-6);
book_put('ch01.pc.g', g);
book_put('ch01.pc.tau', tau_n);
book_put('ch01.pc.mun', mu_n);
book_put('ch01.pc.mup', mu_p);
book_put('ch01.pc.ell', ell);
book_put('ch01.pc.w', w);
book_put('ch01.pc.H', H);
book_put('ch01.pc.Vb', V_b);
book_put('ch01.pc.T', T);
book_put('ch01.pc.lam', lam_0);
book_put('ch01.pc.alpha', alpha);
book_put('ch01.pc.nr', n_r);
book_put('ch01.pc.dnss', dn_ss);
book_put('ch01.pc.dntau', dn_tau);
book_put('ch01.pc.dntaufrac', dn_tau / dn_ss);
book_put('ch01.pc.ton99', t_on99);
book_put('ch01.pc.toff10', t_off10);
book_put('ch01.pc.dsigma', d_sigma);
book_put('ch01.pc.dG', d_G);
book_put('ch01.pc.Iph', I_ph);
book_put('ch01.pc.sigmazero', sigma_0);
book_put('ch01.pc.Gzero', G_0);
book_put('ch01.pc.Izero', I_0);
book_put('ch01.pc.dGfrac', d_G / G_0);
book_put('ch01.pc.inj', inj);
book_put('ch01.pc.Dn', D_n);
book_put('ch01.pc.Ln', L_n);
book_put('ch01.pc.LE', L_E);
book_put('ch01.pc.meanratio', mean_ratio);
book_put('ch01.pc.meanloss', 1.0 - mean_ratio);
book_put('ch01.pc.Smax', S_max);
book_put('ch01.pc.lamg', lam_g);
book_put('ch01.pc.RF', R_F);
book_put('ch01.pc.alphaH', alpha * H);
book_put('ch01.pc.absorbed', absorbed);
book_put('ch01.pc.Popt', P_opt);
book_put('ch01.pc.Pdark', P_dark);
book_put('ch01.pc.Pabs', P_abs);
book_put('ch01.pc.Rsink', R_sink);
book_put('ch01.pc.dTself', dT_self);
book_put('ch01.pc.tcIzero', tc_I0);
book_put('ch01.pc.driftfrac', drift_frac);
book_put('ch01.pc.redp', red_p);
book_put('ch01.pc.redn', red_n);
book_put('ch01.pc.dox', d_ox);
book_put('ch01.pc.dRfilm', dR_film);
book_put('ch01.pc.Npts', N_pts);
book_put('ch01.pc.nend', n_end);
book_put('ch01.pc.Nstored', N_stored);
book_put('ch01.pc.balance', abs(balance));

% validation: the build stops if a check fails
book_check(abs(balance) < 1e-6, 'balance check failed');
book_check(inj < 0.1, 'not low-level injection');
book_check(L_E < 0.05 * ell && L_n < 0.05 * ell, 'transport to the contacts not negligible');
book_check(lam_0 < lam_g, 'photon energy below the band gap: no generation');
book_check(0.95 < mean_ratio && mean_ratio < 1.0, 'uniform model off by more than 5 %');
book_check(dT_self < 0.1 && dR_film < 0.02, 'self-heating or film reflectance too large');
