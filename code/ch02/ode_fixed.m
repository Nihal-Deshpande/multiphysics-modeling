function [t, y] = ode_fixed(method, f, J, t_end, y0, n_steps)
% ODE_FIXED  Fixed-step ODE methods of Chapter 2 (twin of odesolvers.py).
%   method: 'euler', 'heun', 'midpoint', 'rk4', 'ab2', 'backward_euler',
%   'crank_nicolson' or 'bdf2'. f(t, y) returns a row vector; J(t, y) is
%   the Jacobian df/dy (used by the implicit methods only).
dt = t_end / n_steps;
t = linspace(0, t_end, n_steps + 1)';
m = numel(y0);
y = zeros(n_steps + 1, m);
y(1, :) = y0;
I = eye(m);
f_old = [];
for k = 1:n_steps
    tk = t(k); yk = y(k, :);
    fk = f(tk, yk);
    t1 = tk + dt;
    switch method
        case 'euler'
            y(k + 1, :) = yk + dt * fk;
        case 'heun'
            k2 = f(tk + dt, yk + dt * fk);
            y(k + 1, :) = yk + dt * (fk + k2) / 2;
        case 'midpoint'
            k2 = f(tk + dt / 2, yk + dt / 2 * fk);
            y(k + 1, :) = yk + dt * k2;
        case 'rk4'
            k2 = f(tk + dt / 2, yk + dt / 2 * fk);
            k3 = f(tk + dt / 2, yk + dt / 2 * k2);
            k4 = f(tk + dt, yk + dt * k3);
            y(k + 1, :) = yk + dt * (fk + 2 * k2 + 2 * k3 + k4) / 6;
        case 'ab2'
            if k == 1
                k2 = f(tk + dt, yk + dt * fk);
                y(k + 1, :) = yk + dt * (fk + k2) / 2;
            else
                y(k + 1, :) = yk + dt * (3 * fk - f_old) / 2;
            end
        case 'backward_euler'
            y(k + 1, :) = newton_(@(z) z - yk - dt * f(t1, z), ...
                                  @(z) I - dt * J(t1, z), yk + dt * fk);
        case 'crank_nicolson'
            y(k + 1, :) = newton_(@(z) z - yk - dt / 2 * (fk + f(t1, z)), ...
                                  @(z) I - dt / 2 * J(t1, z), yk + dt * fk);
        case 'bdf2'
            if k == 1
                y(k + 1, :) = newton_(@(z) z - yk - dt / 2 * (fk + f(t1, z)), ...
                                      @(z) I - dt / 2 * J(t1, z), yk + dt * fk);
            else
                ym = y(k - 1, :);
                y(k + 1, :) = newton_(@(z) z - 4 / 3 * yk + ym / 3 - 2 / 3 * dt * f(t1, z), ...
                                      @(z) I - 2 / 3 * dt * J(t1, z), yk + dt * fk);
            end
        otherwise
            error('unknown method %s', method);
    end
    f_old = fk;
end
end

function y = newton_(g, dg, y)
% Newton's method for a row vector y
for it = 1:20
    dy = -(dg(y) \ g(y)')';
    y = y + dy;
    if max(abs(dy)) <= 1e-14 * (1 + max(abs(y)))
        break
    end
end
end
