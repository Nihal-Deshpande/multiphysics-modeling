% Worked Problem 3.5 -- When one temperature is not enough: cooling a water-filled sphere.
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'common'));
% BEGIN given
r_o = 22e-3; k = 0.613; rho = 997; c = 4179; h = 10;
T_i = 25; T_inf = 4; T_goal = 10; n_terms = 40;
eps = 0.96; sigma_SB = 5.670374419e-8;
% END given
% BEGIN solve
alpha = k / (rho * c);
Bi = h * r_o / k; Bi_lump = h * (r_o / 3) / k;
z = sphere_roots(Bi, n_terms);
Cn = 4 * (sin(z) - z .* cos(z)) ./ (2 * z - sin(2 * z));
E = @(t) Cn .* exp(-z.^2 * alpha * t / r_o^2);
centre = @(t) sum(E(t));
mean_ = @(t) sum(3 * E(t) .* (sin(z) - z .* cos(z)) ./ z.^3);
surface = @(t) sum(E(t) .* sin(z) ./ z);
theta_goal = (T_goal - T_inf) / (T_i - T_inf);
tau = rho * c * (r_o / 3) / h;
t_lump = tau * log(1 / theta_goal);
a = 0; b = 20 * tau;
for it = 1:200
    m = (a + b) / 2;
    if centre(m) > theta_goal, a = m; else, b = m; end
end
t_centre = (a + b) / 2;
T_lin = (T_i + T_inf) / 2 + 273.15;
h_rad = 4 * eps * sigma_SB * T_lin^3;
one_err = @(Fo) abs(Cn(1) * exp(-z(1)^2 * Fo) / sum(Cn .* exp(-z.^2 * Fo)) - 1);
Fo_centre = alpha * t_centre / r_o^2;
book_check(Fo_centre > 0.2, 'ch03_wp5_egg: Fo_centre > 0.2');
% END solve
book_put('ch03.egg.r', r_o);
book_put('ch03.egg.h', h);
book_put('ch03.egg.Ti', T_i);
book_put('ch03.egg.Tinf', T_inf);
book_put('ch03.egg.Tgoal', T_goal);
book_put('ch03.egg.alpha', alpha);
book_put('ch03.egg.Bi', Bi);
book_put('ch03.egg.Bilump', Bi_lump);
book_put('ch03.egg.zone', z(1));
book_put('ch03.egg.Cone', Cn(1));
book_put('ch03.egg.tau', tau / 60);
book_put('ch03.egg.tlump', t_lump / 60);
book_put('ch03.egg.tcentre', t_centre / 60);
book_put('ch03.egg.Tmean', T_inf + (T_i - T_inf) * mean_(t_centre));
book_put('ch03.egg.Tsurf', T_inf + (T_i - T_inf) * surface(t_centre));
book_put('ch03.egg.Tclump', T_inf + (T_i - T_inf) * centre(t_lump));
book_put('ch03.egg.ratio', t_centre / t_lump);
book_put('ch03.egg.pct', (t_centre / t_lump - 1) * 100);
book_put('ch03.egg.eps', eps);
book_put('ch03.egg.Tlin', T_lin);
book_put('ch03.egg.meandiff', (T_i - T_inf) * (mean_(t_centre) - exp(-t_centre / tau)));
book_put('ch03.egg.meantpct', (1 - tau * log(1 / mean_(t_centre)) / t_centre) * 100);
book_put('ch03.egg.hrad', h_rad);
book_put('ch03.egg.hconv', h - h_rad);
book_put('ch03.egg.onefive', one_err(0.05) * 100);
book_put('ch03.egg.onetwo', one_err(0.2) * 100);
book_put('ch03.egg.Focentre', Fo_centre);
