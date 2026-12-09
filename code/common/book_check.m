function book_check(condition, message)
% BOOK_CHECK  Stop the script if a check described in the text does not hold.
%   book_check(abs(err) < 1e-12, 'exact solution not reproduced')
%   Twin of bookio.check in Python.
if ~condition
    error('book:check', '%s', message);
end
end
