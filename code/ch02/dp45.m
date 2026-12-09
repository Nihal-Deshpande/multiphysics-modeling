function [ts, ys, nfev, rejected] = dp45(f, t_end, y0, rtol, atol)
% DP45  Adaptive Dormand-Prince 5(4) (twin of dp45 in odesolvers.py).
%   f(t, y) returns a row vector. Returns accepted times and states, the
%   number of calls of f and the number of rejected steps.
c = [0, 1/5, 3/10, 4/5, 8/9, 1, 1];
A = zeros(7, 6);
A(2, 1) = 1/5;
A(3, 1:2) = [3/40, 9/40];
A(4, 1:3) = [44/45, -56/15, 32/9];
A(5, 1:4) = [19372/6561, -25360/2187, 64448/6561, -212/729];
A(6, 1:5) = [9017/3168, -355/33, 46732/5247, 49/176, -5103/18656];
A(7, 1:6) = [35/384, 0, 500/1113, 125/192, -2187/6784, 11/84];
b5 = [35/384, 0, 500/1113, 125/192, -2187/6784, 11/84, 0];
b4 = [5179/57600, 0, 7571/16695, 393/640, -92097/339200, 187/2100, 1/40];
t = 0; y = y0;
ts = t; ys = y;
h = t_end / 100;
k1 = f(t, y);
nfev = 1; rejected = 0;
m = numel(y0);
while t < t_end * (1 - 1e-12)
    h = min(h, t_end - t);
    K = zeros(7, m);
    K(1, :) = k1;
    for i = 2:7
        yi = y;
        for j = 1:i-1
            yi = yi + h * A(i, j) * K(j, :);
        end
        K(i, :) = f(t + c(i) * h, yi);
    end
    nfev = nfev + 6;
    y5 = y; e = zeros(1, m);
    for j = 1:7
        y5 = y5 + h * b5(j) * K(j, :);
        e = e + h * (b5(j) - b4(j)) * K(j, :);
    end
    scale = atol + rtol * max(abs(y), abs(y5));
    err = max(abs(e) ./ scale);
    if err <= 1
        t = t + h; y = y5;
        k1 = K(7, :);
        ts(end + 1, 1) = t; ys(end + 1, :) = y;
    else
        rejected = rejected + 1;
    end
    if err == 0
        fac = 5;
    else
        fac = min(5, max(0.2, 0.9 * err^(-1/5)));
    end
    h = h * fac;
end
end
