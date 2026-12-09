% Section 1.x -- Three kinds of PDE: diffusion, waves and equilibrium, from exact solutions.
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'common'));
% BEGIN given
k = 148; rho = 2330; c_p = 712; k_hot = 25.7; c_p_hot = 967; s_0 = 1e-3; dT_0 = 50; t_heat = [0, 10e-3, 40e-3];
c_0 = 299792458; eps_r = 2.25; w_p = 0.1; V_p = 1.0; t_wave = [0, 2e-9, 4e-9];
V_lid = 100;
% END given
% BEGIN solve
D = k / (rho * c_p);
D_hot = k_hot / (rho * c_p_hot);
heat = @(x, t) dT_0 * s_0 ./ sqrt(s_0^2 + 2 * D * t) .* exp(-x.^2 ./ (2 * (s_0^2 + 2 * D * t)));
x = linspace(-30e-3, 30e-3, 12001);
peak_40 = heat(0, t_heat(end));
area = zeros(1, 3);
for j = 1:3
    area(j) = trapz(x, heat(x, t_heat(j)));
end
area_err = max(abs(area - area(1)) / area(1));
v = c_0 / sqrt(eps_r);
g = @(s) V_p * exp(-s.^2 / (2 * w_p^2));
z = linspace(-1.2, 1.2, 4801);
u4 = 0.5 * (g(z - v * t_wave(end)) + g(z + v * t_wave(end)));
[um, im] = max(u4);
z_peak = v * t_wave(end);   % distance travelled by each half
book_check(abs(abs(z(im)) - z_peak) <= z(2) - z(1), 'check failed: abs(abs(z(im)) - z_peak) <= z(2) - z(1)');
amp_ratio = um / V_p;
nlist = [1, 2, 3, 50]; centre = zeros(1, 4);
for j = 1:4
    u = 0;
    for n = 1:2:(2 * nlist(j) - 1)
        a = n * pi;
        r = exp(a * (0.5 - 1)) * (1 - exp(-2 * a * 0.5)) / (1 - exp(-2 * a));
        u = u + 4 * V_lid / a * r * sin(a * 0.5);
    end
    centre(j) = u;
end
% END solve
book_put('ch01.pde.D', D);
book_put('ch01.pde.Dhot', D_hot);
book_put('ch01.pde.Dratio', D / D_hot);
book_put('ch01.pde.epsr', eps_r);
book_put('ch01.pde.szero', s_0);
book_put('ch01.pde.dTzero', dT_0);
book_put('ch01.pde.theat', t_heat(end));
book_put('ch01.pde.peak', peak_40);
book_put('ch01.pde.v', v);
book_put('ch01.pde.twave', t_wave(end));
book_put('ch01.pde.zpeak', z_peak);
book_put('ch01.pde.amp', amp_ratio);
book_put('ch01.pde.Vlid', V_lid);
for j = 1:4
    book_put(sprintf('ch01.pde.centre%d', nlist(j)), centre(j));
end
for j = [1, 3]
    book_put(sprintf('ch01.pde.cerr%d', nlist(j)), abs(centre(j) - V_lid / 4));
end
book_put('ch01.pde.cerr50', abs(centre(4) - V_lid / 4));
book_check(area_err < 1e-6 && abs(centre(end) - V_lid / 4) < 1e-9, 'check failed: area_err < 1e-6 && abs(centre(end) - V_lid / 4) < 1e-9');
