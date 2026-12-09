% Section 3.3 -- Complementary function and particular integral, input by input.
% tau y' + y = K u(t) with K = U = tau = 1; general solution y = y_p + A e^{-t}.
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'common'));
% BEGIN given
y0 = 0.5; wt = 2; tau_u = 2; t_imp = 1; U_imp = 1; etas = [0.01, 0.001]; tol = 1e-8;
% END given
% BEGIN solve
c = [1, -wt; wt, 1] \ [1; 0]; c_s = c(1); c_c = c(2);
c_e = tau_u / (tau_u - 1);
u  = {@(t) ones(size(t)), @(t) t, @(t) sin(wt * t), @(t) exp(-t / tau_u), @(t) exp(-t)};
yp = {@(t) ones(size(t)), @(t) t - 1, @(t) c_s * sin(wt * t) + c_c * cos(wt * t), ...
      @(t) c_e * exp(-t / tau_u), @(t) t .* exp(-t)};
t = linspace(0, 8, 801)';
o = odeset('RelTol', 1e-12, 'AbsTol', 1e-13);
A = zeros(1, 5); err = zeros(1, 6);
for k = 1:5
    A(k) = y0 - yp{k}(0);
    uk = u{k};
    [~, y] = ode45(@(t, y) uk(t) - y, t, y0, o);
    err(k) = max(abs(y - (yp{k}(t) + A(k) * exp(-t))));
end
[~, y1] = ode45(@(t, y) -y, [0, t_imp], y0, o);
t2 = t(t >= t_imp);
[~, y2] = ode45(@(t, y) -y, t2, y1(end) + U_imp, o);
err(6) = max(abs(y2 - (y0 * exp(-t2) + U_imp * exp(-(t2 - t_imp)))));
t_pk = tau_u * log(tau_u) / (tau_u - 1);
y_pk = c_e * (exp(-t_pk / tau_u) - exp(-t_pk));
tl = linspace(0, 20, 20001);
lim = zeros(1, 2);
for j = 1:2
    tu = 1 + etas(j);
    lim(j) = max(abs(tu / (tu - 1) * (exp(-tl / tu) - exp(-tl)) - tl .* exp(-tl)));
end
% END solve
book_put('ch03.cfpi.y0', y0);
book_put('ch03.cfpi.wt', wt);
book_put('ch03.cfpi.cs', c_s);
book_put('ch03.cfpi.cc', c_c);
book_put('ch03.cfpi.Astep', A(1));
book_put('ch03.cfpi.Aramp', A(2));
book_put('ch03.cfpi.Asine', A(3));
book_put('ch03.cfpi.gain', hypot(c_s, c_c));
book_put('ch03.cfpi.lag', atan2(-c_c, c_s) * 180 / pi);
book_put('ch03.cfpi.tauu', tau_u);
book_put('ch03.cfpi.ce', c_e);
book_put('ch03.cfpi.Aexp', A(4));
book_put('ch03.cfpi.tpk', t_pk);
book_put('ch03.cfpi.ypk', y_pk);
book_put('ch03.cfpi.ypkres', exp(-1));
book_put('ch03.cfpi.lim2', lim(1));
book_put('ch03.cfpi.lim3', lim(2));
book_put('ch03.cfpi.tol', tol);
% switching a sine source onto the system at rest
zc_cf = wt / sqrt(1 + wt^2);             % CF/steady amplitude, switched at the zero
book_put('ch03.cfpi.zccf', zc_cf);
% largest |y| in the first period of the source, in steady amplitudes, from rest:
% source sin(W s) switched at its zero, or cos(W s) switched at its peak
W = [wt, 10, 10]; sw = [0, 0, 1]; pk = zeros(1, 3);
for j = 1:3
  ph = atan(W(j)); s = linspace(0, 2 * pi / W(j), 400001);
  if sw(j)
    y = cos(W(j) * s - ph) - cos(ph) * exp(-s);
  else
    y = sin(W(j) * s - ph) + sin(ph) * exp(-s);
  end
  pk(j) = max(abs(y));
end
book_put('ch03.cfpi.zcpk', pk(1));
book_put('ch03.cfpi.zcpkten', pk(2));
book_put('ch03.cfpi.pkpkten', pk(3));
book_check(max(err) < tol, 'ch03_cfpi: max(err) < tol');

