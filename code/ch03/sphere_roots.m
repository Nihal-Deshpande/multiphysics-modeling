function z = sphere_roots(Bi, n)
% SPHERE_ROOTS  First n roots of 1 - z cot(z) = Bi, one in each ((j-1) pi, j pi).
z = zeros(n, 1);
g = @(x) 1 - x .* cos(x) ./ sin(x) - Bi;
for j = 1:n
    a = (j - 1) * pi + 1e-9; b = j * pi - 1e-9;
    for it = 1:200
        m = (a + b) / 2;
        if g(m) > 0, b = m; else, a = m; end
    end
    z(j) = (a + b) / 2;
end
end
