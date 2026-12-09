% Worked Problem 1.3 -- A light pulse absorbed in a coloured glass filter (optical)
% Runs in MATLAB and GNU Octave.
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'common'));

% BEGIN given
E_p = 0.50;       % pulse energy arriving at the front face, J
n_r = 1.50;       % refractive index of the glass (front face uncoated)
alpha = 200.0;    % absorption coefficient, 1/m
d = 3.0e-3;       % thickness, m
a = 25.0e-3;      % side of the square filter, m
rho = 2500.0;     % density of glass, kg/m^3
c_p = 750.0;      % specific heat capacity of soda-lime glass, J/(kg K) (Incropera A.3)
% END given

% BEGIN solve
R_F = ((n_r - 1) / (n_r + 1))^2;               % front-face reflectance
delta = 1 / alpha;                             % penetration depth, m
E_in = (1 - R_F) * E_p;                        % energy entering the glass, J
T_int = first_order_response(d, 1, 0, delta);  % internal transmittance
E_T = E_in * T_int;                            % leaves through the AR-coated back, J
E_abs = E_in - E_T;                            % absorbed (exact), J

% check: add up the heat deposited layer by layer, alpha * E(x) dx
N_pts = 301;
x = linspace(0, d, N_pts);
E_x = first_order_response(x, E_in, 0, delta);     % energy still travelling at x
E_abs_num = trapz(x, alpha * E_x);
err_abs = (E_abs_num - E_abs) / E_abs;
balance = (E_p - R_F * E_p - E_abs_num - E_T) / E_p;

% what the absorbed energy does to the filter (lumped, no losses)
C_th = rho * a * a * d * c_p;                  % heat capacity, J/K
dT = E_abs / C_th;                             % temperature rise, K
front_to_back = exp(alpha * d);                % heating density ratio
% END solve

book_put('ch01.glass.Ep', E_p);
book_put('ch01.glass.nr', n_r);
book_put('ch01.glass.alpha', alpha);
book_put('ch01.glass.d', d);
book_put('ch01.glass.a', a);
book_put('ch01.glass.rho', rho);
book_put('ch01.glass.cp', c_p);
book_put('ch01.glass.Npts', N_pts);
book_put('ch01.glass.RF', R_F);
book_put('ch01.glass.RFpct', R_F);
book_put('ch01.glass.delta', delta);
book_put('ch01.glass.alphad', alpha * d);
book_put('ch01.glass.Tint', T_int);
book_put('ch01.glass.Ein', E_in);
book_put('ch01.glass.ER', R_F * E_p);
book_put('ch01.glass.ET', E_T);
book_put('ch01.glass.Eabs', E_abs);
book_put('ch01.glass.Eabsnum', E_abs_num);
book_put('ch01.glass.errabs', abs(err_abs));
book_put('ch01.glass.balance', abs(balance));
book_put('ch01.glass.Cth', C_th);
book_put('ch01.glass.dT', dT);
book_put('ch01.glass.ratio', front_to_back);

% validation: the build stops if the balance check fails
book_check(abs(balance) < 1e-6, 'balance check failed');
