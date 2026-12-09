% Section 2.2 -- What a computer does with a number: machine epsilon and cancellation
% Runs in MATLAB and GNU Octave.
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'common'));

% BEGIN fp
eps_m = eps;                              % gap between 1 and the next double
sum_err = (0.1 + 0.2) - 0.3;              % exact answer: 0

x = 1e-8;                                 % a small angle, rad
naive = (1 - cos(x)) / x^2;               % exact limit 1/2; 1 - cos x cancels
stable = 2 * sin(x / 2)^2 / x^2;          % same formula without the subtraction
% END fp

book_put('ch02.fp.eps', eps_m);
book_put('ch02.fp.sumerr', sum_err);
book_put('ch02.fp.x', x);
book_put('ch02.fp.naive', naive);
book_put('ch02.fp.stable', stable);
% exact zero is the point here: every digit has cancelled
book_check(naive == 0 && abs(stable - 0.5) < 1e-12, 'ch02_floating_point.m: naive == 0 && abs(stable - 0.5) < 1e-12');
