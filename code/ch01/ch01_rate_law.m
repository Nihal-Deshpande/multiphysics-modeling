% Section 1.x -- From a rate law to an exponential: many small steps.
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'common'));
% BEGIN steps
ns = [1, 2, 5, 10, 100, 1000];
y_end = (1 - 1 ./ ns).^ns;
rel = abs(y_end - exp(-1)) / exp(-1);
half_life = log(2);
grow = (1 + 1 / 1000)^1000;
% END steps
for k = 1:numel(ns)
    book_put(sprintf('ch01.rate.y%d', ns(k)), y_end(k));
    book_put(sprintf('ch01.rate.err%d', ns(k)), rel(k));
end
book_put('ch01.rate.exact', exp(-1));
book_put('ch01.rate.half', half_life);
book_put('ch01.rate.grow', grow);
book_check(rel(end) < 1e-3 && rel(end-1) < rel(end-2), 'check failed: rel(end) < 1e-3 && rel(end-1) < rel(end-2)');
