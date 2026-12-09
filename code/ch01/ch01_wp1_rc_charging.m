% Worked Problem 1.1 -- Charging a capacitor through a resistor (electrical)
% Runs in MATLAB and GNU Octave.
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'common'));

% BEGIN given
V_s = 5.0;       % source voltage, V
R = 10e3;        % resistance, ohm
C = 100e-9;      % capacitance, F
v_0 = 0.0;       % capacitor voltage at t = 0, V
% END given

% BEGIN solve
tau = R * C;                                   % time constant, s
v_tau = first_order_response(tau, v_0, V_s, tau);
t_99 = time_to_reach(0.99 * V_s, v_0, V_s, tau);

% energy bookkeeping over a long run (20 tau ~ fully charged)
n_end = 20; N_pts = 20001;
t = linspace(0, n_end * tau, N_pts);
v = first_order_response(t, v_0, V_s, tau);
i = (V_s - v) / R;                             % current, A
E_source = trapz(t, V_s * i);                  % energy delivered by source, J
E_resistor = trapz(t, i.^2 * R);               % energy turned into heat, J
E_cap = 0.5 * C * v(end)^2;                    % energy stored, J
balance = (E_source - E_resistor - E_cap) / E_source;
% END solve

book_put('ch01.rc.Vs', V_s);
book_put('ch01.rc.R', R);
book_put('ch01.rc.C', C);
book_put('ch01.rc.tau', tau);
book_put('ch01.rc.vtau', v_tau);
book_put('ch01.rc.vtaufrac', v_tau / V_s);
book_put('ch01.rc.t99', t_99);
book_put('ch01.rc.t99overtau', t_99 / tau);
book_put('ch01.rc.Esource', E_source);
book_put('ch01.rc.Eresistor', E_resistor);
book_put('ch01.rc.Ecap', E_cap);
book_put('ch01.rc.balance', abs(balance));
book_put('ch01.rc.nend', n_end);
book_put('ch01.rc.Npts', N_pts);
book_put('ch01.rc.dtfrac', n_end / (N_pts - 1));

% validation: the build stops if the balance check fails
book_check(abs(balance) < 1e-6, 'balance check failed');
