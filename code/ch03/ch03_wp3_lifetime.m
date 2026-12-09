% Worked Problem 3.3 -- Reading a time constant from digitised data.
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'common'));
% BEGIN given
tau = 20e-6; V0 = 1.0; FS = 1.1; bits = 10; dt = 1e-6; n = 201;
% END given
% BEGIN solve
lsb = FS / 2^bits;
t = (0:n-1)' * dt;
code = floor(V0 * exp(-t / tau) / lsb + 0.5);
v = code * lsb;
m = code >= 20; p = polyfit(t(m), log(v(m)), 1); tau_good = -1 / p(1);
m = code >= 1;  p = polyfit(t(m), log(v(m)), 1); tau_all = -1 / p(1);
% weighted log fit: each squared residual weighted by v^2 (rows scaled by v)
Aw = [t(m), ones(sum(m), 1)] .* v(m); pw = Aw \ (log(v(m)) .* v(m)); tau_w = -1 / pw(1);
tau_area = sum((v(2:end) + v(1:end-1)) / 2) * dt / v(1);
% why the low samples bias the fit: censoring at 0.5 LSB and a plateau at code 1
true_lsb = V0 * exp(-t / tau) / lsb;
one = code == 1;
low = code >= 1 & code < 20;
mean_log = mean(log(code(low) ./ true_lsb(low)));
m = code >= 2;  p = polyfit(t(m), log(v(m)), 1); tau_two = -1 / p(1);
tau_area_off = sum((v(2:end) + v(1:end-1)) / 2 + lsb) * dt / v(1);
% parts of the area-method error
ve = V0 * exp(-t / tau);
area_int = @(y) sum((y(2:end) + y(1:end-1)) / 2) * dt;
e_trap = (area_int(ve) / ve(1) / tau - 1) * 100;
e_zero = area_int((v - ve) .* (code == 0)) / ve(1) / tau * 100;
e_nonzero = area_int((v - ve) .* (code >= 1)) / ve(1) / tau * 100;
e_v0 = (ve(1) / v(1) - 1) * 100;
[tau_nl, u_nl] = ch03_nlls(t, v);
% noise before the converter: the same pseudo-random numbers as the Python twin
sigma = 1.0; M = 1000; m_pm = 2147483647; x_pm = 12345;
uni = zeros(2 * M * n, 1);
for k = 1:2 * M * n
    x_pm = mod(16807 * x_pm, m_pm);
    uni(k) = x_pm / m_pm;
end
uni = reshape(uni, 2, n, M);          % same order as the Python reshape(M, n, 2)
% Park-Miller + Box-Muller: chosen for bit-identical twins, not for quality
allnz = sigma * sqrt(-2 * log(uni(1, :, :))) .* cos(2 * pi * uni(2, :, :));
book_check(abs(mean(allnz(:))) < 0.01 && abs(std(allnz(:), 1) - 1) < 0.01, 'ch03_wp3_lifetime: abs(mean(allnz(:))) < 0.01 && abs(std(allnz(:), 1) - 1) < 0.01');
% the converter is unipolar: a noisy input below zero reads as code 0
mc = zeros(M, 6);
for k = 1:M
    nz = sigma * sqrt(-2 * log(uni(1, :, k)')) .* cos(2 * pi * uni(2, :, k)');
    raw = floor(true_lsb + nz + 0.5);
    ck = min(max(raw, 0), 2^bits - 1);
    vk = ck * lsb;
    m = ck >= 3;  p = polyfit(t(m), log(vk(m)), 1); mc(k, 1) = -1 / p(1);
    Aw = [t(m), ones(sum(m), 1)] .* vk(m); pw = Aw \ (log(vk(m)) .* vk(m)); mc(k, 3) = -1 / pw(1);
    m = ck >= 20; p = polyfit(t(m), log(vk(m)), 1); mc(k, 2) = -1 / p(1);
    [mc(k, 4), mc(k, 5)] = ch03_nlls(t, vk);
    mc(k, 6) = ch03_nlls(t, raw * lsb);
end
rel = (mc(:, [1 2 3 4 6]) / tau - 1) * 100;
bias = mean(rel); spread = std(rel, 1); se = spread / sqrt(M);
book_check(mean_log > 0 && tau_all > tau, 'ch03_wp3_lifetime: mean_log > 0 && tau_all > tau');
book_check(abs(bias(4)) > 5 * se(4) && abs(bias(5)) < 3 * se(5), 'ch03_wp3_lifetime: abs(bias(4)) > 5 * se(4) && abs(bias(5)) < 3 * se(5)');
book_check(spread(4) < spread(2) && bias(1) > 3 && abs(bias(3)) < 0.1, 'ch03_wp3_lifetime: spread(4) < spread(2) && bias(1) > 3 && abs(bias(3)) < 0.1');
% END solve
book_put('ch03.fit.tau', tau);
book_put('ch03.fit.V', V0);
book_put('ch03.fit.FS', FS);
book_put('ch03.fit.bits', bits);
book_put('ch03.fit.dt', dt);
book_put('ch03.fit.n', n);
book_put('ch03.fit.lsb', lsb);
book_put('ch03.fit.ngood', sum(code >= 20));
book_put('ch03.fit.nall', sum(code >= 1));
book_put('ch03.fit.good', tau_good);
book_put('ch03.fit.all', tau_all);
book_put('ch03.fit.area', tau_area);
book_put('ch03.fit.errgood', abs(tau_good / tau - 1) * 100);
book_put('ch03.fit.errall', abs(tau_all / tau - 1) * 100);
book_put('ch03.fit.worse', abs(tau_all / tau - 1) / abs(tau_good / tau - 1));
book_put('ch03.fit.rmsq', 100 / sqrt(12) / 2);
book_put('ch03.fit.maxq', 100 * 0.5 / 2);
book_put('ch03.fit.errarea', abs(tau_area / tau - 1) * 100);
book_put('ch03.fit.none', sum(one));
book_put('ch03.fit.nzero', sum(code == 0));
book_put('ch03.fit.onelo', min(true_lsb(one)));
book_put('ch03.fit.onehi', max(true_lsb(one)));
book_put('ch03.fit.meanlog', mean_log);
book_put('ch03.fit.two', tau_two);
book_put('ch03.fit.errtwo', abs(tau_two / tau - 1) * 100);
book_put('ch03.fit.true14', 1.4);
book_put('ch03.fit.err14', (1 - 1 / 1.4) * 100);
book_put('ch03.fit.ln14', log(1.4));
book_put('ch03.fit.erroff', (tau_area_off - tau_area) / tau * 100);
book_put('ch03.fit.errw', (tau_w / tau - 1) * 100);
book_put('ch03.fit.etrap', e_trap);
book_put('ch03.fit.ezero', e_zero);
book_put('ch03.fit.enonzero', e_nonzero);
book_put('ch03.fit.ev0', e_v0);
book_put('ch03.fit.lsbv0', lsb / v(1) * 100);
book_put('ch03.fit.nl', tau_nl);
book_put('ch03.fit.unl', u_nl);
book_put('ch03.fit.errnl', abs(tau_nl / tau - 1) * 100);
book_put('ch03.fit.sigma', sigma);
book_put('ch03.fit.M', M);
keys = {'three', 'twenty', 'wthree', 'nlls', 'noclip'};
for j = 1:5
    book_put(['ch03.fit.bias', keys{j}], bias(j));
    book_put(['ch03.fit.sd', keys{j}], spread(j));
    book_put(['ch03.fit.se', keys{j}], se(j));
end
book_put('ch03.fit.umed', median(mc(:, 5)) / tau * 100);
