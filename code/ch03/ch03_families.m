% Section 3.3 -- Families of responses: input, initial value and system varied.
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'common'));
% BEGIN given
widths = [2, 1, 0.5, 0.1]; wts = [0.1, 1, 10]; t_back = 5;
% END given
% BEGIN solve
t = linspace(0, 6, 6001)';
imp = exp(-t); stp = 1 - exp(-t);
g = gradient(stp, t(2) - t(1));
d_step = max(abs(g(6:end-5) - imp(6:end-5)));
tt = linspace(0, 40, 40001); area_imp = trapz(tt, exp(-tt));
o = odeset('RelTol', 1e-11, 'AbsTol', 1e-12);
[~, y] = ode45(@(t, y) 1 - y, t, 2, o);
superpos = max(abs(y - (2 * exp(-t) + 1 - exp(-t))));
% END solve
wk = {'2', '1', '05', '01'};
for j = 1:4
    book_put(['ch03.fam.peak', wk{j}], (1 - exp(-widths(j))) / widths(j));
end
sk = {'01', '1', '10'};
for j = 1:3
    book_put(['ch03.fam.gain', sk{j}], 1 / sqrt(1 + wts(j)^2));
    book_put(['ch03.fam.phase', sk{j}], atan(wts(j)) * 180 / pi);
end
book_put('ch03.fam.dstep', d_step);
book_put('ch03.fam.superpos', superpos);
book_put('ch03.fam.areaimp', area_imp);
book_put('ch03.fam.memory', exp(-5) * 100);
book_put('ch03.fam.back', exp(t_back));
book_check(superpos < 1e-9, 'ch03_families: superpos < 1e-9');
