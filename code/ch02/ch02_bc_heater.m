% Section 2.5 -- One heater plate, three boundary conditions (Dirichlet, Neumann, Robin).
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'common'));
% BEGIN given
L = 10e-3;         % plate thickness, m
k = 36.0;          % thermal conductivity, alumina (Appendix B, Incropera Table A.2), W/(m K)
q_V = 1.0e7;       % heat generated per volume, W/m^3
T_0 = 20.0;        % left face, clamped to a water-cooled plate, degC
T_inf = 20.0;      % surroundings of the right face, degC
h = 1000.0;        % heat transfer coefficient of a water jet (Robin case), W/(m^2 K)
N = 20;            % intervals
% END given

% BEGIN solve
cases = {'dirichlet', 'neumann', 'robin'}; hs = [0, 0, h]; keys = {'D', 'N', 'R'};
Tmax = zeros(1, 3);
for c = 1:3
    dx = L / N;
    A = zeros(N + 1); b = -q_V * dx^2 / k * ones(N + 1, 1);
    A(1, 1) = 1; b(1) = T_0;                           % Dirichlet on the left
    for i = 2:N                                        % second difference
        A(i, i-1:i+1) = [1, -2, 1];
    end
    if strcmp(cases{c}, 'dirichlet')
        A(N+1, N+1) = 1; b(N+1) = T_0;
    else                                               % ghost node eliminated
        Bi_cell = hs(c) * dx / k;
        A(N+1, N:N+1) = [2, -2 - 2 * Bi_cell];
        b(N+1) = b(N+1) - 2 * Bi_cell * T_inf;
    end
    T = A \ b;
    x = linspace(0, L, N + 1)';
    if c == 1
        Tex = T_0 + q_V / (2 * k) * x .* (L - x);
    else
        Bi = hs(c) * L / k;
        c1 = (q_V * L * (1 + Bi / 2) - hs(c) * (T_0 - T_inf)) / (k * (1 + Bi));
        Tex = T_0 + c1 * x - q_V / (2 * k) * x.^2;
    end
    book_check(max(abs(T - Tex)) < 1e-9, 'ch02_bc_heater.m: max(abs(T - Tex)) < 1e-9');
    Tmax(c) = max(T);
    book_put(sprintf('ch02.bc.Tmax%s', keys{c}), max(T));
    book_put(sprintf('ch02.bc.Tright%s', keys{c}), T(end));
end
% END solve
book_check(Tmax(1) < Tmax(3) && Tmax(3) < Tmax(2), 'ch02_bc_heater.m: Tmax(1) < Tmax(3) && Tmax(3) < Tmax(2)');
book_put('ch02.bc.L', L);
book_put('ch02.bc.k', k);
book_put('ch02.bc.qV', q_V);
book_put('ch02.bc.Tzero', T_0);
book_put('ch02.bc.Tinf', T_inf);
book_put('ch02.bc.h', h);
book_put('ch02.bc.N', N);
book_put('ch02.bc.Bi', h * L / k);
book_put('ch02.bc.rise', q_V * L^2 / (2 * k));
