function book_put(key, value)
% BOOK_PUT  Record one number for the book (MATLAB and Octave).
%   book_put('ch01.rc.tau', tau) writes the raw SI value under the same
%   key as the Python twin. The build compares the two. Formatting lives
%   on the Python side only.
fprintf('%-32s %.10g\n', key, value);
fname = getenv('BOOK_RESULTS');
if ~isempty(fname)
    fid = fopen(fname, 'a');
    fprintf(fid, '%s %.17g\n', key, value);
    fclose(fid);
end
end
