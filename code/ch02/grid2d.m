function [x, y, X, Y] = grid2d(x_min, x_max, y_min, y_max, nx, ny)
% GRID2D  Nodes of a 2D grid; X(j, i) = x(i), Y(j, i) = y(j) (rows are y).
% BEGIN grid
x = linspace(x_min, x_max, nx);
y = linspace(y_min, y_max, ny);
[X, Y] = meshgrid(x, y);
% END grid
end
