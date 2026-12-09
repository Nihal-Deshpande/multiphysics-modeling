% Worked Problem 2.5 -- Choosing a time step for an electronics module (thermal).
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, '..', 'common')); addpath(fullfile(here, '..', 'ch01'));
% BEGIN given
P = 50.0;                   % power switched on at t = 0, W
C_1 = 2.0; R_1 = 0.5;       % die and base plate: J/K, K/W to the heatsink
C_2 = 400.0; R_2 = 0.5;     % heatsink: J/K, K/W to the air
budget = 1.0;               % thermocouple accuracy, K
share = 0.1;                % the solver may use a tenth of it
% typical specifications quoted in Section 2.9 (error budget)
spec_R = 0.01;              % resistor tolerance, 1 % class
spec_C = 0.10;              % ceramic capacitor tolerance, 10 % class
spec_TC = 1.5;              % type K thermocouple, IEC 60584-1 class 1, K
% END given

% BEGIN solve
A = [-1 / (R_1 * C_1), 1 / (R_1 * C_1);
     1 / (R_1 * C_2), -(1 / R_1 + 1 / R_2) / C_2];
src = [P / C_1, 0];
rhs = @(t, th) (A * th(:) + src(:)).';                 % th: rises above ambient, K
[V, D] = eig(A); lam = diag(D).';                      % A = V diag(lam) V^-1
taus = sort(-1 ./ real(lam)); tau_fast = taus(1); tau_slow = taus(2);
t_end = 5 * tau_slow;                                  % run until it has settled
th_ss = -(A \ src(:));                                 % final rises, K
c = V \ th_ss;                                         % modal amplitudes of the start
die_exact = @(t) th_ss(1) - real(exp(t(:) * lam) * (V(1, :).' .* c));
tol = share * budget;
names = {'euler', 'rk4'}; solvers = {@euler_fixed, @rk4_fixed}; orders = [1, 4];
n_final = zeros(1, 2);
for m = 1:2
    n_0 = ceil(t_end / (0.5 * tau_fast));              % trial run: dt = tau_fast/2
    [t, th] = solvers{m}(rhs, t_end, [0, 0], n_0);
    e_0 = max(abs(th(:, 1) - die_exact(t)));
    n_pred = ceil(n_0 * (e_0 / tol)^(1 / orders(m)));  % from error = K dt^q
    n_need = n_pred;
    [t, th] = solvers{m}(rhs, t_end, [0, 0], n_need);
    e_need = max(abs(th(:, 1) - die_exact(t)));
    while e_need > tol                                 % verify; refine if the model failed
        n_need = ceil(1.25 * n_need);
        [t, th] = solvers{m}(rhs, t_end, [0, 0], n_need);
        e_need = max(abs(th(:, 1) - die_exact(t)));
    end
    book_check(e_need <= tol, 'ch02_wp5_step_choice.m: e_need <= tol');
    n_final(m) = n_need;
    book_put(sprintf('ch02.step.%snpred', names{m}), n_pred);
    book_put(sprintf('ch02.step.%snzero', names{m}), n_0);
    book_put(sprintf('ch02.step.%sezero', names{m}), e_0);
    book_put(sprintf('ch02.step.%sn', names{m}), n_need);
    book_put(sprintf('ch02.step.%sdt', names{m}), t_end / n_need);
    book_put(sprintf('ch02.step.%se', names{m}), e_need);
end
% END solve
book_put('ch02.step.P', P);
book_put('ch02.step.Cone', C_1);
book_put('ch02.step.Rone', R_1);
book_put('ch02.step.Ctwo', C_2);
book_put('ch02.step.Rtwo', R_2);
book_put('ch02.step.budget', budget);
book_put('ch02.step.specR', spec_R);
book_put('ch02.step.specC', spec_C);
book_put('ch02.step.specTC', spec_TC);
book_put('ch02.step.rss', sqrt(1 + 0.1^2));
% property change over the 50 K rise (300 -> 350 K), Incropera Tables A.1
rel = @(p) (p(2) - p(1)) / 2 / p(1);
book_put('ch02.step.dcpcu', rel([385, 397]));
book_put('ch02.step.dcpal', rel([903, 949]));
book_put('ch02.step.dcpsi', rel([712, 790]));
book_put('ch02.step.dksi', -rel([148, 98.9]));
book_put('ch02.step.tol', tol);
book_put('ch02.step.taufast', tau_fast);
book_put('ch02.step.tauslow', tau_slow);
book_put('ch02.step.tend', t_end);
book_put('ch02.step.thdie', th_ss(1));
book_put('ch02.step.ratio', tau_slow / tau_fast);
book_put('ch02.step.speedup', n_final(1) / n_final(2));
