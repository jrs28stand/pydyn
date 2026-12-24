function [ z, f, g, ExitFlag ] = lcp( M, q, varargin )
% Stand-in for the compiled Lemke LCP solver that DynareOBC downloads (not available under Octave here):
% Lemke's complementary pivoting with a lexicographic ratio test.  w = M z + q >= 0, z >= 0, w' z = 0.
% DynareOBC checks every returned solution itself.  ExitFlag 1: solved, -1: ray termination or pivot limit.
    M = full( M ); q = full( q( : ) ); n = numel( q );
    z = zeros( n, 1 ); f = 0; g = []; ExitFlag = 1;
    if all( q >= 0 ), return; end
    % columns: w (1..n), z (n+1..2n), artificial (2n+1), rhs
    T = [ eye( n ), -M, -ones( n, 1 ), q ];
    basis = 1 : n;
    [ ~, r ] = min( q );
    entering = 2 * n + 1;
    for it = 1 : 50 * n + 100
        T( r, : ) = T( r, : ) / T( r, entering );
        for i = [ 1 : r - 1, r + 1 : n ]
            T( i, : ) = T( i, : ) - T( i, entering ) * T( r, : );
        end
        leaving = basis( r );
        basis( r ) = entering;
        if leaving == 2 * n + 1
            for i = 1 : n
                if basis( i ) > n, z( basis( i ) - n ) = T( i, end ); end
            end
            return
        end
        if leaving <= n, entering = leaving + n; else, entering = leaving - n; end
        d = T( :, entering );
        cand = find( d > 1e-11 );
        if isempty( cand ), break; end
        V = bsxfun( @rdivide, T( cand, [ end, 1 : n ] ), d( cand ) );
        art = find( basis( cand ) == 2 * n + 1 );
        keep = find( V( :, 1 ) <= min( V( :, 1 ) ) + 1e-12 );
        if ~isempty( art ) && any( keep == art )
            r = cand( art );
        else
            [ ~, order ] = sortrows( V( keep, : ) );
            r = cand( keep( order( 1 ) ) );
        end
    end
    ExitFlag = -1;
end
