% Worked Problem 3.2 -- A photodiode and its load resistor: signal size against speed.
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'common'));
% BEGIN given
R_resp = 0.5; P = 100e-6; C = 10e-12; R_L = [50, 10e3]; T_p = 100e-9;
lam = 850e-9; V_b = 5.0; W_dep = 30e-6; alpha_abs = 535e2;
v_sat = 1.0e5; mu_n = 1400e-4; mu_p = 450e-4; vs_n = 1.07e5; beta_n = 1.11; vs_p = 8.37e4; beta_p = 1.21;
n_si = 3.650; eps_r = 11.9; eps_0 = 8.8541878188e-12; V_FD = 3.0; C_buf = 0.5e-12; C_probe = 10e-12;
e_ch = 1.602176634e-19; h_P = 6.62607015e-34; c_0 = 299792458.0;
% END given
% BEGIN solve
I = R_resp * P;
o = odeset('RelTol', 1e-10, 'AbsTol', 1e-14);
book_put('ch03.pd.resp', R_resp);
book_put('ch03.pd.P', P);
book_put('ch03.pd.C', C);
book_put('ch03.pd.Tp', T_p);
book_put('ch03.pd.I', I);
eta = R_resp * h_P * c_0 / (e_ch * lam);
book_check(eta < 1, 'ch03_wp2_photodiode: eta < 1');
book_put('ch03.pd.lam', lam);
book_put('ch03.pd.eta', eta);
book_put('ch03.pd.Rmax', e_ch * lam / (h_P * c_0));
book_put('ch03.pd.Vb', V_b);
book_put('ch03.pd.Wdep', W_dep);
E_f = V_b / W_dep;
vdr = @(mu, vs, b) mu * E_f / (1 + (mu * E_f / vs)^b)^(1 / b);
v_e = vdr(mu_n, vs_n, beta_n); v_h = vdr(mu_p, vs_p, beta_p);
t_tre = W_dep / v_e; t_trh = W_dep / v_h;
book_put('ch03.pd.E', E_f);
book_put('ch03.pd.vsat', v_sat); book_put('ch03.pd.Esat', v_sat / mu_n);
book_put('ch03.pd.ve', v_e); book_put('ch03.pd.vh', v_h);
book_put('ch03.pd.ttre', t_tre); book_put('ch03.pd.ttrh', t_trh);
book_put('ch03.pd.trratiohi', t_trh / (R_L(2) * C));
book_put('ch03.pd.vfrac', I * R_L(2) / V_b * 100);
f_abs = 1 - exp(-alpha_abs * W_dep); book_check(eta < f_abs, 'ch03_wp2_photodiode: eta < f_abs');
R_bare = ((n_si - 1) / (n_si + 1))^2; eta_bare = (1 - R_bare) * f_abs;
v_min = V_b - I * R_L(2);
book_check(v_min > V_FD && eta_bare < eta && t_trh > t_tre, 'ch03_wp2_photodiode: v_min > V_FD && eta_bare < eta && t_trh > t_tre');
book_put('ch03.pd.nsi', n_si); book_put('ch03.pd.Rbare', R_bare);
book_put('ch03.pd.etabare', eta_bare); book_put('ch03.pd.Rar', (1 - eta / f_abs) * 100);
book_put('ch03.pd.area', C * W_dep / (eps_r * eps_0));
book_put('ch03.pd.VFD', V_FD); book_put('ch03.pd.vmin', v_min);
book_put('ch03.pd.Cbuf', C_buf); book_put('ch03.pd.Cprobe', C_probe);
book_put('ch03.pd.alpha', alpha_abs); book_put('ch03.pd.fabs', f_abs);
book_put('ch03.pd.Rratio', R_L(2) / R_L(1)); book_put('ch03.pd.trratio', t_trh / (R_L(1) * C));
book_put('ch03.pd.gbw', I / (2 * pi * C));
keys = {'lo', 'hi'};
for j = 1:2
    R = R_L(j); tau = R * C;
    [t, v] = ode45(@(t, v) (I - v / R) / C, [0, T_p], 0, o);
    peak = v(end); exact = I * R * (1 - exp(-T_p / tau));
    err = abs(peak - exact) / exact;
    k = keys{j};
    book_put(['ch03.pd.R', k], R);
    book_put(['ch03.pd.tau', k], tau);
    book_put(['ch03.pd.tr', k], tau * log(9));
    book_put(['ch03.pd.vss', k], I * R);
    book_put(['ch03.pd.peak', k], peak);
    book_put(['ch03.pd.err', k], err);
    book_check(err < 1e-8, 'ch03_wp2_photodiode: err < 1e-8');
    f3(j) = 1 / (2 * pi * tau);
end
% END solve
book_put('ch03.pd.flo', f3(1));
book_put('ch03.pd.fhi', f3(2));
