% Worked Problem 1.2 -- A mug of coffee cooling on a desk (thermal)
% Runs in MATLAB and GNU Octave.
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'common'));

% BEGIN given
m = 0.30;         % mass of coffee (treated as water), kg
c_p = 4190.0;     % c_p of saturated water at 70 degC, Cengel & Ghajar Table A-9 (Appendix B), J/(kg K)
h = 10.0;         % combined convection + radiation coefficient, W/(m^2 K)
A = 0.035;        % surface area losing heat, m^2
T_0 = 85.0;       % initial temperature, degC
T_inf = 21.0;     % room temperature, degC
T_drink = 60.0;   % comfortable drinking temperature, degC
C_mug = 300.0;    % heat capacity of a ceramic mug (neglected in the model), J/K
% END given

% BEGIN solve
C_th = m * c_p;                    % heat capacity, J/K
R_th = 1.0 / (h * A);              % thermal resistance to the room, K/W
tau = R_th * C_th;                 % time constant, s
t_drink = time_to_reach(T_drink, T_0, T_inf, tau);

% energy check: heat lost through the surface = drop in stored energy
N_pts = 10001;
t = linspace(0, t_drink, N_pts);
T = first_order_response(t, T_0, T_inf, tau);
Phi = (T - T_inf) / R_th;                      % heat flow rate to room, W
Q_surface = trapz(t, Phi);                     % heat lost, J
Q_stored = C_th * (T_0 - T_drink);             % drop in stored energy, J
balance = (Q_surface - Q_stored) / Q_stored;

% size of the neglected mug wall (pre-warmed mug that follows the coffee)
tau_wall = R_th * (C_th + C_mug);
t_drink_wall = time_to_reach(T_drink, T_0, T_inf, tau_wall);
% sensitivity to h: t_drink is proportional to 1/h; +-20 % in h
t_drink_hhi = time_to_reach(T_drink, T_0, T_inf, C_th / (1.2 * h * A));
t_drink_hlo = time_to_reach(T_drink, T_0, T_inf, C_th / (0.8 * h * A));
% END solve

book_put('ch01.mug.m', m);
book_put('ch01.mug.cp', c_p);
book_put('ch01.mug.h', h);
book_put('ch01.mug.A', A);
book_put('ch01.mug.Tzero', T_0);
book_put('ch01.mug.Tinf', T_inf);
book_put('ch01.mug.Tdrink', T_drink);
book_put('ch01.mug.Cth', C_th);
book_put('ch01.mug.Rth', R_th);
book_put('ch01.mug.tau', tau);
book_put('ch01.mug.taumin', tau);
book_put('ch01.mug.tdrink', t_drink);
book_put('ch01.mug.tdrinkmin', t_drink);
book_put('ch01.mug.Qstored', Q_stored);
book_put('ch01.mug.Qsurface', Q_surface);
book_put('ch01.mug.balance', abs(balance));
book_put('ch01.mug.Npts', N_pts);
book_put('ch01.mug.Cmug', C_mug);
book_put('ch01.mug.Cmugfrac', C_mug / C_th);
book_put('ch01.mug.tauwallmin', tau_wall);
book_put('ch01.mug.tdwallmin', t_drink_wall);
book_put('ch01.mug.tdhhimin', t_drink_hhi);
book_put('ch01.mug.tdhlomin', t_drink_hlo);

% validation: the build stops if the balance check fails
book_check(abs(balance) < 1e-6, 'balance check failed');
