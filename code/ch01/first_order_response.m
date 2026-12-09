function y = first_order_response(s, y0, y_inf, tau)
% FIRST_ORDER_RESPONSE  Exact solution of dy/ds = -(y - y_inf)/tau, y(0) = y0.
%   s is time t (circuits, heat, carriers) or depth x (light in a slab).
% BEGIN response
y = y_inf + (y0 - y_inf) .* exp(-s ./ tau);
% END response
end
