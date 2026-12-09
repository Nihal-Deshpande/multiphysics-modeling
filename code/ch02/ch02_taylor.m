% Section 2.3 -- Taylor series: finite differences, their order, and the round-off floor.
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'common'));
% BEGIN fd
f = @exp; x0 = 1.0;                       % test function and point; f' = f'' = e
exact = exp(1.0);
forward = @(dx) (f(x0 + dx) - f(x0)) ./ dx;                     % order 1
central = @(dx) (f(x0 + dx) - f(x0 - dx)) ./ (2 * dx);          % order 2
second  = @(dx) (f(x0 + dx) - 2 * f(x0) + f(x0 - dx)) ./ dx.^2; % f'', order 2

dxs = 0.1 ./ 2.^(0:3);                    % 0.1, 0.05, 0.025, 0.0125
err_f = abs(forward(dxs) - exact) / exact;
err_c = abs(central(dxs) - exact) / exact;
err_2 = abs(second(dxs) - exact) / exact;
p_f = log2(err_f(end-1) / err_f(end));
p_c = log2(err_c(end-1) / err_c(end));
p_2 = log2(err_2(end-1) / err_2(end));

sweep = 10.^(-1:-0.25:-14);               % round-off floor: steps down to 1e-14
ef = abs(forward(sweep) - exact) / exact;
ec = abs(central(sweep) - exact) / exact;
dx_best_f = sqrt(2 * eps);                % minimises dx/2 + eps/dx
dx_best_c = (1.5 * eps)^(1/3);            % minimises dx^2/6 + eps/(2 dx)
model_f = sqrt(2 * eps);                  % model error at the best forward step
model_c = 0.5 * (1.5 * eps)^(2/3);        % model error at the best central step
dev_f = max(abs(err_f ./ (dxs / 2) - 1));   % leading Taylor terms against
dev_c = max(abs(err_c ./ (dxs.^2 / 6) - 1)); % the measured errors
noise_tc = 0.05;                          % thermocouple noise of the example, K
% END fd

names = {'fwd', 'cen', 'sec'}; errs = {err_f, err_c, err_2};
for k = 1:3
    book_put(sprintf('ch02.taylor.%sfirst', names{k}), errs{k}(1));
    book_put(sprintf('ch02.taylor.%slast', names{k}), errs{k}(end));
end
book_put('ch02.taylor.pfwd', p_f);
book_put('ch02.taylor.pcen', p_c);
book_put('ch02.taylor.psec', p_2);
book_put('ch02.taylor.dxbestf', dx_best_f);
book_put('ch02.taylor.dxbestc', dx_best_c);
book_put('ch02.taylor.modelf', model_f);
book_put('ch02.taylor.modelc', model_c);
book_put('ch02.taylor.devmax', max(dev_f, dev_c));
book_put('ch02.taylor.noise', noise_tc);
book_put('ch02.taylor.minf', min(ef));
book_put('ch02.taylor.minc', min(ec));
book_put('ch02.taylor.tinyf', ef(end));
book_check(abs(p_f - 1) < 0.05 && abs(p_c - 2) < 0.01 && abs(p_2 - 2) < 0.01, 'ch02_taylor.m: abs(p_f - 1) < 0.05 && abs(p_c - 2) < 0.01 && abs(p_2 - 2) < 0.01');
book_check(min(ec) < 1e-9 && 1e-9 < min(ef) && min(ef) < 1e-7, 'ch02_taylor.m: min(ec) < 1e-9 && 1e-9 < min(ef) && min(ef) < 1e-7');
book_check(ef(end) > 1e3 * min(ef), 'ch02_taylor.m: ef(end) > 1e3 * min(ef)');
