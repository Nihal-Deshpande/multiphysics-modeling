% Section 3.3 -- Figures of merit of a first-order system (rise, settling, bandwidth).
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'common'));
% BEGIN solve
t10 = log(1 / 0.9); t90 = log(1 / 0.1);
rise = t90 - t10;
t_bw = rise / (2 * pi);
ps = [5, 2, 1, 0.1]; settle = log(100 ./ ps);
ws = [0.5, 1, 2, 5]; pulse = 1 - exp(-ws);
p63 = 1 - exp(-1); db3 = 20 * log10(1 / sqrt(2));
db_dec = 20 * log10(1 / sqrt(1 + 100^2)) - 20 * log10(1 / sqrt(1 + 10^2));
c2 = zeros(1, 2); levs = [0.1, 0.9];
for j = 1:2
    a = 0; b = 20;
    for it = 1:200
        m = (a + b) / 2;
        if 1 - (1 + m) * exp(-m) < levs(j), a = m; else, b = m; end
    end
    c2(j) = (a + b) / 2;
end
t_bw2 = (c2(2) - c2(1)) * sqrt(sqrt(2) - 1) / (2 * pi);
% END solve
book_put('ch03.resp.rise', rise);
book_put('ch03.resp.tbw', t_bw);
pk = {'5', '2', '1', '01'}; wk = {'05', '1', '2', '5'};
for j = 1:4
    book_put(['ch03.resp.settle', pk{j}], settle(j));
    book_put(['ch03.resp.pulse', wk{j}], pulse(j));
end
book_put('ch03.resp.p63', p63 * 100);
book_put('ch03.resp.db3', db3);
book_put('ch03.resp.dbdec', db_dec);
book_put('ch03.resp.tbwtwo', t_bw2);
book_put('ch03.resp.tr100', t_bw / 100e6);
book_put('ch03.resp.bw100', 100e6);
book_check(abs(rise - log(9)) < 1e-14, 'ch03_responses: abs(rise - log(9)) < 1e-14');
