function [ta, u] = ch03_nlls(tt, y)
% CH03_NLLS  Fit A exp(-t/tau) + c by least squares (Worked Problem 3.3).
%   tau by golden section, A and c linear. Returns tau and its standard
%   uncertainty from the covariance of the fit.
a = 5e-6; b = 80e-6; g = (sqrt(5) - 1) / 2;
c = b - g * (b - a); d = a + g * (b - a);
fc = ssr(tt, y, c); fd = ssr(tt, y, d);
for k = 1:80
    if fc < fd
        b = d; d = c; fd = fc; c = b - g * (b - a); fc = ssr(tt, y, c);
    else
        a = c; c = d; fc = fd; d = a + g * (b - a); fd = ssr(tt, y, d);
    end
end
ta = (a + b) / 2;
[S, p] = ssr(tt, y, ta);
E = exp(-tt / ta);
J = [E, p(1) * tt / ta^2 .* E, ones(size(tt))];
cov = S / (numel(tt) - 3) * inv(J' * J);
u = sqrt(cov(2, 2));
end

function [S, p] = ssr(tt, y, ta)
X = [exp(-tt / ta), ones(size(tt))];
p = X \ y;
r = y - X * p;
S = r' * r;
end
