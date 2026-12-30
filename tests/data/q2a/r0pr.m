
Q = {};
Q{end+1} = struct('name','y');
Q{end+1} = struct('name','y','type',2,'plot',0);
Q{end+1} = struct('name','y','type',3,'plot',2);
Q{end+1} = struct('name','y','type',4);
Q{end+1} = struct('name','y','type',5,'plot',0,'aux',struct('y','p','type',1,'islog',0,'GYTREND0',0.002));
Q{end+1} = struct('name','y','type',6,'plot',0,'aux',struct('y','p','type',1,'islog',1,'GYTREND0',0));
Q{end+1} = struct('name','y','type',7,'plot',0,'aux',struct('y','p','type',2,'islog',0,'GYTREND0',0.001));
Q{end+1} = struct('name','y','type',8,'plot',0,'aux',struct('y','p','type',[1 2],'islog',0,'GYTREND0',0.001));
Q{end+1} = struct('name','y','islog',1,'GYTREND0',0.005,'cumfix',0,'plot',0);
Q{end+1} = struct('name','y','islog',2,'plot',0);
Q{end+1} = struct('gname','zz','tex_gname','z','name','y','plot',0);
P=struct();
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=0;
  if 0>0, o.plot_shock_decomp.q2a=Q{0}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c0=z; P.c0_ss=ss; catch e, disp(['PROBE c0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=0;
  if 1>0, o.plot_shock_decomp.q2a=Q{1}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c1=z; P.c1_ss=ss; catch e, disp(['PROBE c1: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=0;
  if 2>0, o.plot_shock_decomp.q2a=Q{2}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c2=z; P.c2_ss=ss; catch e, disp(['PROBE c2: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=0;
  if 3>0, o.plot_shock_decomp.q2a=Q{3}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c3=z; P.c3_ss=ss; catch e, disp(['PROBE c3: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=0;
  if 4>0, o.plot_shock_decomp.q2a=Q{4}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c4=z; P.c4_ss=ss; catch e, disp(['PROBE c4: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=0;
  if 5>0, o.plot_shock_decomp.q2a=Q{5}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c5=z; P.c5_ss=ss; catch e, disp(['PROBE c5: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=0;
  if 6>0, o.plot_shock_decomp.q2a=Q{6}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c6=z; P.c6_ss=ss; catch e, disp(['PROBE c6: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=0;
  if 7>0, o.plot_shock_decomp.q2a=Q{7}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c7=z; P.c7_ss=ss; catch e, disp(['PROBE c7: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=0;
  if 8>0, o.plot_shock_decomp.q2a=Q{8}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c8=z; P.c8_ss=ss; catch e, disp(['PROBE c8: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=0;
  if 9>0, o.plot_shock_decomp.q2a=Q{9}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c9=z; P.c9_ss=ss; catch e, disp(['PROBE c9: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=0;
  if 10>0, o.plot_shock_decomp.q2a=Q{10}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c10=z; P.c10_ss=ss; catch e, disp(['PROBE c10: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=0;
  if 11>0, o.plot_shock_decomp.q2a=Q{11}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c11=z; P.c11_ss=ss; catch e, disp(['PROBE c11: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=0; o.plot_shock_decomp.flip=1; o.plot_shock_decomp.diff=1;
  if 1>0, o.plot_shock_decomp.q2a=Q{1}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.f1=z; P.f1_ss=ss; catch e, disp(['PROBE f1: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=0; o.plot_shock_decomp.flip=1; o.plot_shock_decomp.diff=1;
  if 5>0, o.plot_shock_decomp.q2a=Q{5}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.f5=z; P.f5_ss=ss; catch e, disp(['PROBE f5: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
oo_.probe=P;
