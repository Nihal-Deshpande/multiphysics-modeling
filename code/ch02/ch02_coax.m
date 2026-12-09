% Section 2.3 -- Coordinates change the answer: a coaxial cable solved in r.
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'common'));
% BEGIN given
a = 0.42e-3; b = 1.475e-3;   % inner-conductor and shield radii, m
C_0 = 299792458.0;           % speed of light in vacuum (exact), m/s
eps_r = 2.25;                % relative permittivity of polyethylene
EPS_0 = 8.8541878188e-12;    % vacuum permittivity (CODATA 2022), F/m
V = 1.0;                     % inner conductor at V, shield at 0 V
% END given

% BEGIN solve
Ns = [10, 20, 40]; Cs = zeros(1, 3);
for k = 1:3
    N = Ns(k);
    r = linspace(a, b, N + 1)'; dr = r(2) - r(1);
    r_half = 0.5 * (r(1:end-1) + r(2:end));      % radii midway between nodes
    A = zeros(N + 1); rhs = zeros(N + 1, 1);
    A(1, 1) = 1; rhs(1) = V;                     % Dirichlet: inner conductor
    A(N+1, N+1) = 1;                             % Dirichlet: shield at 0 V
    for i = 2:N                                  % flux in = flux out, per radian
        A(i, i-1:i+1) = [r_half(i-1), -(r_half(i-1) + r_half(i)), r_half(i)];
    end
    phi = A \ rhs;
    flux = r_half(1) * (phi(1) - phi(2)) / dr;
    Cs(k) = 2 * pi * eps_r * EPS_0 * flux / V;
end
C_exact = 2 * pi * eps_r * EPS_0 / log(b / a);            % cylindrical solution
Z_0 = log(b / a) / (2 * pi * C_0 * EPS_0 * sqrt(eps_r));  % (1/2pi) sqrt(mu_0/eps) ln(b/a), ohm
C_from_Z = sqrt(eps_r) / (C_0 * Z_0);                     % C' = sqrt(eps_r)/(c_0 Z_0)
v_wave = C_0 / sqrt(eps_r);                                % wave speed in the cable, m/s
C_plate = eps_r * EPS_0 * 2 * pi * (a + b) / 2 / (b - a); % flat-plate guess
errs = abs(Cs - C_exact) / C_exact;
p_obs = log2(errs(end-1) / errs(end));
% END solve

book_put('ch02.coax.a', a);
book_put('ch02.coax.b', b);
book_put('ch02.coax.epsr', eps_r);
book_put('ch02.coax.Cexact', C_exact);
book_put('ch02.coax.Zzero', Z_0);
book_put('ch02.coax.vwave', v_wave);
book_put('ch02.coax.Cplate', C_plate);
book_put('ch02.coax.plateerr', C_plate / C_exact - 1);
book_put('ch02.coax.errten', errs(1));
book_put('ch02.coax.errforty', errs(end));
book_put('ch02.coax.p', p_obs);
book_check(abs(p_obs - 2) < 0.05 && errs(end) < 1e-3, 'ch02_coax.m: abs(p_obs - 2) < 0.05 && errs(end) < 1e-3');
book_check(abs(C_from_Z / C_exact - 1) < 1e-12, 'ch02_coax.m: abs(C_from_Z / C_exact - 1) < 1e-12');
book_check(C_plate / C_exact - 1 > 0.05, 'ch02_coax.m: C_plate / C_exact - 1 > 0.05');
