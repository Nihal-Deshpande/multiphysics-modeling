% Section 3.6 -- What Bi < 0.1 means for a plate, a long cylinder and a sphere.
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'common'));
% BEGIN given
Bi = 0.1;
T_w = 1273.15; T_wall = 300; eps_w = 0.7; s_w = 775e-6; rho_si = 2330; T_end = 973.15;
T_si = [1200, 1500]; k_si_tab = [25.7, 22.7]; c_si_tab = [967, 992]; sigma_SB = 5.670374419e-8;
E_st = 210e9; rho_st = 7854; L_br = 0.5; b_br = 0.040; t_br = 0.010;
k_ss = 14.9; h_air = 100; k_gl = 1.4; h_wat = 500;
% END given
% BEGIN solve
names = {'plate', 'cyl', 'sph'}; nn = [1, 2, 3];
upper = [pi / 2, 2.404825557695773, pi];
for j = 1:3
    B = nn(j) * Bi;
    switch j
        case 1, g = @(b) b * tan(b) - B; ratio = @(b) cos(b);
        case 2, g = @(b) b * besselj(1, b) / besselj(0, b) - B; ratio = @(b) besselj(0, b);
        case 3, g = @(b) 1 - b / tan(b) - B; ratio = @(b) sin(b) / b;
    end
    a = 1e-9; b = upper(j) - 1e-9;
    for it = 1:200
        m = (a + b) / 2;
        if sign(g(m)) == sign(g(a)), a = m; else, b = m; end
    end
    beta = (a + b) / 2;
    d(j) = 1 - ratio(beta);
    book_put(['ch03.lump.Bi', names{j}], B);
    book_put(['ch03.lump.beta', names{j}], beta);
    book_put(['ch03.lump.diff', names{j}], d(j) * 100);
    book_put(['ch03.lump.fast', names{j}], (nn(j) * B / beta^2 - 1) * 100);
end
k_si = interp1(T_si, k_si_tab, T_w); c_si = interp1(T_si, c_si_tab, T_w);
h_tan = 4 * eps_w * sigma_SB * T_w^3;
h_sec = eps_w * sigma_SB * (T_w^4 - T_wall^4) / (T_w - T_wall);
Bi_w = h_tan * (s_w / 2) / k_si;
tau_tan = rho_si * c_si * (s_w / 2) / h_tan; tau_sec = rho_si * c_si * (s_w / 2) / h_sec;
t_diff = s_w^2 / (pi^2 * k_si / (rho_si * c_si));
c_wave = sqrt(E_st / rho_st); t_wave = L_br / c_wave;
t_axial = 4 * L_br / c_wave;
f_bend = 1.8751040687^2 / (2 * pi) * sqrt(E_st * t_br^2 / (12 * rho_st)) / L_br^2;
% radiative cool-down, constant c_p, T^4 law: t = int dT / rate
C_area = rho_si * c_si * s_w / 2;
irate = @(T) C_area ./ (eps_w * sigma_SB * (T.^4 - T_wall^4));
T_e = T_wall + (T_w - T_wall) / exp(1);
t_1e = quadgk(irate, T_e, T_w, 'RelTol', 1e-12, 'AbsTol', 0);
t_end = quadgk(irate, T_end, T_w, 'RelTol', 1e-12, 'AbsTol', 0);
t_end_sec = tau_sec * log((T_w - T_wall) / (T_end - T_wall));
rate0 = (T_w - T_wall) / tau_sec;
L_fin = sqrt(k_si * s_w / (2 * h_tan));
Lc_ss = 0.1 * k_ss / h_air; Lc_gl = 0.1 * k_gl / h_wat;
% sphere at the limit (Bi_r = 0.3): largest error of the lumped mean
Br = 3 * Bi; betas = zeros(1, 200);
for n = 1:200
    g = @(b) 1 - b / tan(b) - Br; a = (n - 1) * pi + 1e-9; b = n * pi - 1e-9;
    for it = 1:200
        m = (a + b) / 2;
        if sign(g(m)) == sign(g(a)), a = m; else, b = m; end
    end
    betas(n) = (a + b) / 2;
end
Cn = 4 * (sin(betas) - betas .* cos(betas)) ./ (2 * betas - sin(2 * betas));
wn = 3 * (sin(betas) - betas .* cos(betas)) ./ betas.^3;
Fo = linspace(0, 3, 30001)';
mean_ex = exp(-Fo * betas.^2) * (Cn .* wn)';
mean_err = max(abs(exp(-3 * Br * Fo) - mean_ex));
% END solve
book_put('ch03.lump.Tw', T_w - 273.15); book_put('ch03.lump.epsw', eps_w); book_put('ch03.lump.sw', s_w);
book_put('ch03.lump.htan', h_tan); book_put('ch03.lump.hsec', h_sec); book_put('ch03.lump.Biw', Bi_w);
book_put('ch03.lump.tautan', tau_tan); book_put('ch03.lump.tausec', tau_sec); book_put('ch03.lump.tdiff', t_diff);
book_put('ch03.lump.cwave', c_wave); book_put('ch03.lump.Lbr', L_br);
book_put('ch03.lump.Twall', T_wall); book_put('ch03.lump.rate0', rate0);
book_put('ch03.lump.tonee', t_1e); book_put('ch03.lump.Tend', T_end - 273.15);
book_put('ch03.lump.tend', t_end); book_put('ch03.lump.tendsec', t_end_sec);
book_put('ch03.lump.Lfin', L_fin); book_put('ch03.lump.Est', E_st); book_put('ch03.lump.rhost', rho_st);
book_put('ch03.lump.bbr', b_br); book_put('ch03.lump.tbr', t_br);
book_put('ch03.lump.taxial', t_axial); book_put('ch03.lump.fbend', f_bend); book_put('ch03.lump.Tbend', 1 / f_bend);
book_put('ch03.lump.Lcss', Lc_ss); book_put('ch03.lump.Lcgl', Lc_gl); book_put('ch03.lump.meanerr', mean_err * 100);
book_check(d(1) < d(2) && d(2) < d(3), 'ch03_lumped: d(1) < d(2) && d(2) < d(3)');
