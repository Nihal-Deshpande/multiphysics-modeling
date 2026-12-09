function [t, y] = euler_fixed(f, t_end, y0, n_steps)
% EULER_FIXED  Explicit (forward) Euler with a fixed step.
%   Integrates dy/dt = f(t, y) from t = 0 to t_end in n_steps equal steps.
%   y0 is a row vector; row k+1 of y holds the state at t(k+1).
% BEGIN euler
dt = t_end / n_steps;
t = linspace(0, t_end, n_steps + 1)';
y = zeros(n_steps + 1, numel(y0));
y(1, :) = y0;
for k = 1:n_steps
    y(k + 1, :) = y(k, :) + dt * f(t(k), y(k, :));   % follow the slope for one step
end
% END euler
end
