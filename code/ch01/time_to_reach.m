function s = time_to_reach(y_target, y0, y_inf, tau)
% TIME_TO_REACH  Value of s at which the first-order response equals y_target.
s = tau * log((y0 - y_inf) / (y_target - y_inf));
end
