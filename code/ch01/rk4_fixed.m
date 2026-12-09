function [t, y] = rk4_fixed(f, t_end, y0, n_steps)
% RK4_FIXED  Classical fourth-order Runge-Kutta with a fixed step.
%   Integrates dy/dt = f(t, y) from t = 0 to t_end in n_steps equal steps.
%   y0 is a row vector; row k+1 of y holds the state at t(k+1).
% BEGIN rk4
dt = t_end / n_steps;
t = linspace(0, t_end, n_steps + 1)';
y = zeros(n_steps + 1, numel(y0));
y(1, :) = y0;
for k = 1:n_steps
    k1 = f(t(k), y(k, :));
    k2 = f(t(k) + dt / 2, y(k, :) + dt / 2 * k1);
    k3 = f(t(k) + dt / 2, y(k, :) + dt / 2 * k2);
    k4 = f(t(k) + dt, y(k, :) + dt * k3);
    y(k + 1, :) = y(k, :) + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4);
end
% END rk4
end
