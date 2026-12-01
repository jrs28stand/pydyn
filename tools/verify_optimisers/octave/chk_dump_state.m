function chk_dump_state(tag)
% Dump Octave's rand and randn generator state (625 doubles each) and the next 5000 uniforms and normals, then restore the
% state, so the run itself is not perturbed.  File: $CHK_LOG.<tag>.state (doubles: 625 + 625 + 5000 + 5000).
setenv('CHK_PHASE', 'optimiser');
s_r = double(rand('state')); s_n = double(randn('state'));
u = rand(5000, 1); rand('state', s_r);
z = randn(5000, 1); randn('state', s_n);
fid = fopen([getenv('CHK_LOG') '.' tag '.state'], 'w');
fwrite(fid, [s_r(:); s_n(:); u; z], 'double');
fclose(fid);
fid = fopen(getenv('CHK_LOG'), 'a');
fwrite(fid, [-1; 0; 0], 'double');            % marker record: n = -1 means "optimiser starts here"
fclose(fid);
end
