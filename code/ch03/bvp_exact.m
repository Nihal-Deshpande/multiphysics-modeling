function dn = bvp_exact(x, W, L, D, S, dn0)
% BVP_EXACT  Exact solution of dn'' = dn/L^2, dn(0) = dn0, -D dn'(W) = S dn(W).
u = (W - x) / L; w = W / L;
if isinf(S)
    dn = dn0 * sinh(u) / sinh(w);
else
    s = S * L / D;
    dn = dn0 * (cosh(u) + s * sinh(u)) / (cosh(w) + s * sinh(w));
end
end
