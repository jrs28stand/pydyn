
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
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=0;
  if 0>0, o.plot_shock_decomp.q2a=Q{0}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c0_1_0=z; P.c0_1_0_ss=ss; catch e, disp(['PROBE c0_1_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=28;
  if 0>0, o.plot_shock_decomp.q2a=Q{0}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c0_1_28=z; P.c0_1_28_ss=ss; catch e, disp(['PROBE c0_1_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=30;
  if 0>0, o.plot_shock_decomp.q2a=Q{0}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c0_1_30=z; P.c0_1_30_ss=ss; catch e, disp(['PROBE c0_1_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=40;
  if 0>0, o.plot_shock_decomp.q2a=Q{0}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c0_1_40=z; P.c0_1_40_ss=ss; catch e, disp(['PROBE c0_1_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=0;
  if 0>0, o.plot_shock_decomp.q2a=Q{0}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c0_2_0=z; P.c0_2_0_ss=ss; catch e, disp(['PROBE c0_2_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=28;
  if 0>0, o.plot_shock_decomp.q2a=Q{0}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c0_2_28=z; P.c0_2_28_ss=ss; catch e, disp(['PROBE c0_2_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=30;
  if 0>0, o.plot_shock_decomp.q2a=Q{0}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c0_2_30=z; P.c0_2_30_ss=ss; catch e, disp(['PROBE c0_2_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=40;
  if 0>0, o.plot_shock_decomp.q2a=Q{0}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c0_2_40=z; P.c0_2_40_ss=ss; catch e, disp(['PROBE c0_2_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=0;
  if 0>0, o.plot_shock_decomp.q2a=Q{0}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c0_3_0=z; P.c0_3_0_ss=ss; catch e, disp(['PROBE c0_3_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=28;
  if 0>0, o.plot_shock_decomp.q2a=Q{0}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c0_3_28=z; P.c0_3_28_ss=ss; catch e, disp(['PROBE c0_3_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=30;
  if 0>0, o.plot_shock_decomp.q2a=Q{0}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c0_3_30=z; P.c0_3_30_ss=ss; catch e, disp(['PROBE c0_3_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=40;
  if 0>0, o.plot_shock_decomp.q2a=Q{0}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c0_3_40=z; P.c0_3_40_ss=ss; catch e, disp(['PROBE c0_3_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=0;
  if 1>0, o.plot_shock_decomp.q2a=Q{1}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c1_1_0=z; P.c1_1_0_ss=ss; catch e, disp(['PROBE c1_1_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=28;
  if 1>0, o.plot_shock_decomp.q2a=Q{1}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c1_1_28=z; P.c1_1_28_ss=ss; catch e, disp(['PROBE c1_1_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=30;
  if 1>0, o.plot_shock_decomp.q2a=Q{1}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c1_1_30=z; P.c1_1_30_ss=ss; catch e, disp(['PROBE c1_1_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=40;
  if 1>0, o.plot_shock_decomp.q2a=Q{1}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c1_1_40=z; P.c1_1_40_ss=ss; catch e, disp(['PROBE c1_1_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=0;
  if 1>0, o.plot_shock_decomp.q2a=Q{1}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c1_2_0=z; P.c1_2_0_ss=ss; catch e, disp(['PROBE c1_2_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=28;
  if 1>0, o.plot_shock_decomp.q2a=Q{1}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c1_2_28=z; P.c1_2_28_ss=ss; catch e, disp(['PROBE c1_2_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=30;
  if 1>0, o.plot_shock_decomp.q2a=Q{1}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c1_2_30=z; P.c1_2_30_ss=ss; catch e, disp(['PROBE c1_2_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=40;
  if 1>0, o.plot_shock_decomp.q2a=Q{1}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c1_2_40=z; P.c1_2_40_ss=ss; catch e, disp(['PROBE c1_2_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=0;
  if 1>0, o.plot_shock_decomp.q2a=Q{1}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c1_3_0=z; P.c1_3_0_ss=ss; catch e, disp(['PROBE c1_3_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=28;
  if 1>0, o.plot_shock_decomp.q2a=Q{1}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c1_3_28=z; P.c1_3_28_ss=ss; catch e, disp(['PROBE c1_3_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=30;
  if 1>0, o.plot_shock_decomp.q2a=Q{1}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c1_3_30=z; P.c1_3_30_ss=ss; catch e, disp(['PROBE c1_3_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=40;
  if 1>0, o.plot_shock_decomp.q2a=Q{1}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c1_3_40=z; P.c1_3_40_ss=ss; catch e, disp(['PROBE c1_3_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=0;
  if 2>0, o.plot_shock_decomp.q2a=Q{2}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c2_1_0=z; P.c2_1_0_ss=ss; catch e, disp(['PROBE c2_1_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=28;
  if 2>0, o.plot_shock_decomp.q2a=Q{2}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c2_1_28=z; P.c2_1_28_ss=ss; catch e, disp(['PROBE c2_1_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=30;
  if 2>0, o.plot_shock_decomp.q2a=Q{2}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c2_1_30=z; P.c2_1_30_ss=ss; catch e, disp(['PROBE c2_1_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=40;
  if 2>0, o.plot_shock_decomp.q2a=Q{2}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c2_1_40=z; P.c2_1_40_ss=ss; catch e, disp(['PROBE c2_1_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=0;
  if 2>0, o.plot_shock_decomp.q2a=Q{2}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c2_2_0=z; P.c2_2_0_ss=ss; catch e, disp(['PROBE c2_2_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=28;
  if 2>0, o.plot_shock_decomp.q2a=Q{2}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c2_2_28=z; P.c2_2_28_ss=ss; catch e, disp(['PROBE c2_2_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=30;
  if 2>0, o.plot_shock_decomp.q2a=Q{2}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c2_2_30=z; P.c2_2_30_ss=ss; catch e, disp(['PROBE c2_2_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=40;
  if 2>0, o.plot_shock_decomp.q2a=Q{2}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c2_2_40=z; P.c2_2_40_ss=ss; catch e, disp(['PROBE c2_2_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=0;
  if 2>0, o.plot_shock_decomp.q2a=Q{2}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c2_3_0=z; P.c2_3_0_ss=ss; catch e, disp(['PROBE c2_3_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=28;
  if 2>0, o.plot_shock_decomp.q2a=Q{2}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c2_3_28=z; P.c2_3_28_ss=ss; catch e, disp(['PROBE c2_3_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=30;
  if 2>0, o.plot_shock_decomp.q2a=Q{2}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c2_3_30=z; P.c2_3_30_ss=ss; catch e, disp(['PROBE c2_3_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=40;
  if 2>0, o.plot_shock_decomp.q2a=Q{2}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c2_3_40=z; P.c2_3_40_ss=ss; catch e, disp(['PROBE c2_3_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=0;
  if 3>0, o.plot_shock_decomp.q2a=Q{3}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c3_1_0=z; P.c3_1_0_ss=ss; catch e, disp(['PROBE c3_1_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=28;
  if 3>0, o.plot_shock_decomp.q2a=Q{3}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c3_1_28=z; P.c3_1_28_ss=ss; catch e, disp(['PROBE c3_1_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=30;
  if 3>0, o.plot_shock_decomp.q2a=Q{3}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c3_1_30=z; P.c3_1_30_ss=ss; catch e, disp(['PROBE c3_1_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=40;
  if 3>0, o.plot_shock_decomp.q2a=Q{3}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c3_1_40=z; P.c3_1_40_ss=ss; catch e, disp(['PROBE c3_1_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=0;
  if 3>0, o.plot_shock_decomp.q2a=Q{3}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c3_2_0=z; P.c3_2_0_ss=ss; catch e, disp(['PROBE c3_2_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=28;
  if 3>0, o.plot_shock_decomp.q2a=Q{3}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c3_2_28=z; P.c3_2_28_ss=ss; catch e, disp(['PROBE c3_2_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=30;
  if 3>0, o.plot_shock_decomp.q2a=Q{3}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c3_2_30=z; P.c3_2_30_ss=ss; catch e, disp(['PROBE c3_2_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=40;
  if 3>0, o.plot_shock_decomp.q2a=Q{3}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c3_2_40=z; P.c3_2_40_ss=ss; catch e, disp(['PROBE c3_2_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=0;
  if 3>0, o.plot_shock_decomp.q2a=Q{3}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c3_3_0=z; P.c3_3_0_ss=ss; catch e, disp(['PROBE c3_3_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=28;
  if 3>0, o.plot_shock_decomp.q2a=Q{3}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c3_3_28=z; P.c3_3_28_ss=ss; catch e, disp(['PROBE c3_3_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=30;
  if 3>0, o.plot_shock_decomp.q2a=Q{3}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c3_3_30=z; P.c3_3_30_ss=ss; catch e, disp(['PROBE c3_3_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=40;
  if 3>0, o.plot_shock_decomp.q2a=Q{3}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c3_3_40=z; P.c3_3_40_ss=ss; catch e, disp(['PROBE c3_3_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=0;
  if 4>0, o.plot_shock_decomp.q2a=Q{4}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c4_1_0=z; P.c4_1_0_ss=ss; catch e, disp(['PROBE c4_1_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=28;
  if 4>0, o.plot_shock_decomp.q2a=Q{4}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c4_1_28=z; P.c4_1_28_ss=ss; catch e, disp(['PROBE c4_1_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=30;
  if 4>0, o.plot_shock_decomp.q2a=Q{4}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c4_1_30=z; P.c4_1_30_ss=ss; catch e, disp(['PROBE c4_1_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=40;
  if 4>0, o.plot_shock_decomp.q2a=Q{4}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c4_1_40=z; P.c4_1_40_ss=ss; catch e, disp(['PROBE c4_1_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=0;
  if 4>0, o.plot_shock_decomp.q2a=Q{4}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c4_2_0=z; P.c4_2_0_ss=ss; catch e, disp(['PROBE c4_2_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=28;
  if 4>0, o.plot_shock_decomp.q2a=Q{4}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c4_2_28=z; P.c4_2_28_ss=ss; catch e, disp(['PROBE c4_2_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=30;
  if 4>0, o.plot_shock_decomp.q2a=Q{4}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c4_2_30=z; P.c4_2_30_ss=ss; catch e, disp(['PROBE c4_2_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=40;
  if 4>0, o.plot_shock_decomp.q2a=Q{4}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c4_2_40=z; P.c4_2_40_ss=ss; catch e, disp(['PROBE c4_2_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=0;
  if 4>0, o.plot_shock_decomp.q2a=Q{4}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c4_3_0=z; P.c4_3_0_ss=ss; catch e, disp(['PROBE c4_3_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=28;
  if 4>0, o.plot_shock_decomp.q2a=Q{4}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c4_3_28=z; P.c4_3_28_ss=ss; catch e, disp(['PROBE c4_3_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=30;
  if 4>0, o.plot_shock_decomp.q2a=Q{4}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c4_3_30=z; P.c4_3_30_ss=ss; catch e, disp(['PROBE c4_3_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=40;
  if 4>0, o.plot_shock_decomp.q2a=Q{4}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c4_3_40=z; P.c4_3_40_ss=ss; catch e, disp(['PROBE c4_3_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=0;
  if 5>0, o.plot_shock_decomp.q2a=Q{5}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c5_1_0=z; P.c5_1_0_ss=ss; catch e, disp(['PROBE c5_1_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=28;
  if 5>0, o.plot_shock_decomp.q2a=Q{5}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c5_1_28=z; P.c5_1_28_ss=ss; catch e, disp(['PROBE c5_1_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=30;
  if 5>0, o.plot_shock_decomp.q2a=Q{5}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c5_1_30=z; P.c5_1_30_ss=ss; catch e, disp(['PROBE c5_1_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=40;
  if 5>0, o.plot_shock_decomp.q2a=Q{5}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c5_1_40=z; P.c5_1_40_ss=ss; catch e, disp(['PROBE c5_1_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=0;
  if 5>0, o.plot_shock_decomp.q2a=Q{5}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c5_2_0=z; P.c5_2_0_ss=ss; catch e, disp(['PROBE c5_2_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=28;
  if 5>0, o.plot_shock_decomp.q2a=Q{5}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c5_2_28=z; P.c5_2_28_ss=ss; catch e, disp(['PROBE c5_2_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=30;
  if 5>0, o.plot_shock_decomp.q2a=Q{5}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c5_2_30=z; P.c5_2_30_ss=ss; catch e, disp(['PROBE c5_2_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=40;
  if 5>0, o.plot_shock_decomp.q2a=Q{5}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c5_2_40=z; P.c5_2_40_ss=ss; catch e, disp(['PROBE c5_2_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=0;
  if 5>0, o.plot_shock_decomp.q2a=Q{5}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c5_3_0=z; P.c5_3_0_ss=ss; catch e, disp(['PROBE c5_3_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=28;
  if 5>0, o.plot_shock_decomp.q2a=Q{5}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c5_3_28=z; P.c5_3_28_ss=ss; catch e, disp(['PROBE c5_3_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=30;
  if 5>0, o.plot_shock_decomp.q2a=Q{5}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c5_3_30=z; P.c5_3_30_ss=ss; catch e, disp(['PROBE c5_3_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=40;
  if 5>0, o.plot_shock_decomp.q2a=Q{5}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c5_3_40=z; P.c5_3_40_ss=ss; catch e, disp(['PROBE c5_3_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=0;
  if 6>0, o.plot_shock_decomp.q2a=Q{6}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c6_1_0=z; P.c6_1_0_ss=ss; catch e, disp(['PROBE c6_1_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=28;
  if 6>0, o.plot_shock_decomp.q2a=Q{6}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c6_1_28=z; P.c6_1_28_ss=ss; catch e, disp(['PROBE c6_1_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=30;
  if 6>0, o.plot_shock_decomp.q2a=Q{6}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c6_1_30=z; P.c6_1_30_ss=ss; catch e, disp(['PROBE c6_1_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=40;
  if 6>0, o.plot_shock_decomp.q2a=Q{6}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c6_1_40=z; P.c6_1_40_ss=ss; catch e, disp(['PROBE c6_1_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=0;
  if 6>0, o.plot_shock_decomp.q2a=Q{6}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c6_2_0=z; P.c6_2_0_ss=ss; catch e, disp(['PROBE c6_2_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=28;
  if 6>0, o.plot_shock_decomp.q2a=Q{6}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c6_2_28=z; P.c6_2_28_ss=ss; catch e, disp(['PROBE c6_2_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=30;
  if 6>0, o.plot_shock_decomp.q2a=Q{6}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c6_2_30=z; P.c6_2_30_ss=ss; catch e, disp(['PROBE c6_2_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=40;
  if 6>0, o.plot_shock_decomp.q2a=Q{6}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c6_2_40=z; P.c6_2_40_ss=ss; catch e, disp(['PROBE c6_2_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=0;
  if 6>0, o.plot_shock_decomp.q2a=Q{6}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c6_3_0=z; P.c6_3_0_ss=ss; catch e, disp(['PROBE c6_3_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=28;
  if 6>0, o.plot_shock_decomp.q2a=Q{6}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c6_3_28=z; P.c6_3_28_ss=ss; catch e, disp(['PROBE c6_3_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=30;
  if 6>0, o.plot_shock_decomp.q2a=Q{6}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c6_3_30=z; P.c6_3_30_ss=ss; catch e, disp(['PROBE c6_3_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=40;
  if 6>0, o.plot_shock_decomp.q2a=Q{6}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c6_3_40=z; P.c6_3_40_ss=ss; catch e, disp(['PROBE c6_3_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=0;
  if 7>0, o.plot_shock_decomp.q2a=Q{7}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c7_1_0=z; P.c7_1_0_ss=ss; catch e, disp(['PROBE c7_1_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=28;
  if 7>0, o.plot_shock_decomp.q2a=Q{7}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c7_1_28=z; P.c7_1_28_ss=ss; catch e, disp(['PROBE c7_1_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=30;
  if 7>0, o.plot_shock_decomp.q2a=Q{7}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c7_1_30=z; P.c7_1_30_ss=ss; catch e, disp(['PROBE c7_1_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=40;
  if 7>0, o.plot_shock_decomp.q2a=Q{7}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c7_1_40=z; P.c7_1_40_ss=ss; catch e, disp(['PROBE c7_1_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=0;
  if 7>0, o.plot_shock_decomp.q2a=Q{7}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c7_2_0=z; P.c7_2_0_ss=ss; catch e, disp(['PROBE c7_2_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=28;
  if 7>0, o.plot_shock_decomp.q2a=Q{7}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c7_2_28=z; P.c7_2_28_ss=ss; catch e, disp(['PROBE c7_2_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=30;
  if 7>0, o.plot_shock_decomp.q2a=Q{7}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c7_2_30=z; P.c7_2_30_ss=ss; catch e, disp(['PROBE c7_2_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=40;
  if 7>0, o.plot_shock_decomp.q2a=Q{7}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c7_2_40=z; P.c7_2_40_ss=ss; catch e, disp(['PROBE c7_2_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=0;
  if 7>0, o.plot_shock_decomp.q2a=Q{7}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c7_3_0=z; P.c7_3_0_ss=ss; catch e, disp(['PROBE c7_3_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=28;
  if 7>0, o.plot_shock_decomp.q2a=Q{7}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c7_3_28=z; P.c7_3_28_ss=ss; catch e, disp(['PROBE c7_3_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=30;
  if 7>0, o.plot_shock_decomp.q2a=Q{7}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c7_3_30=z; P.c7_3_30_ss=ss; catch e, disp(['PROBE c7_3_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=40;
  if 7>0, o.plot_shock_decomp.q2a=Q{7}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c7_3_40=z; P.c7_3_40_ss=ss; catch e, disp(['PROBE c7_3_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=0;
  if 8>0, o.plot_shock_decomp.q2a=Q{8}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c8_1_0=z; P.c8_1_0_ss=ss; catch e, disp(['PROBE c8_1_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=28;
  if 8>0, o.plot_shock_decomp.q2a=Q{8}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c8_1_28=z; P.c8_1_28_ss=ss; catch e, disp(['PROBE c8_1_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=30;
  if 8>0, o.plot_shock_decomp.q2a=Q{8}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c8_1_30=z; P.c8_1_30_ss=ss; catch e, disp(['PROBE c8_1_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=40;
  if 8>0, o.plot_shock_decomp.q2a=Q{8}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c8_1_40=z; P.c8_1_40_ss=ss; catch e, disp(['PROBE c8_1_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=0;
  if 8>0, o.plot_shock_decomp.q2a=Q{8}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c8_2_0=z; P.c8_2_0_ss=ss; catch e, disp(['PROBE c8_2_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=28;
  if 8>0, o.plot_shock_decomp.q2a=Q{8}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c8_2_28=z; P.c8_2_28_ss=ss; catch e, disp(['PROBE c8_2_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=30;
  if 8>0, o.plot_shock_decomp.q2a=Q{8}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c8_2_30=z; P.c8_2_30_ss=ss; catch e, disp(['PROBE c8_2_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=40;
  if 8>0, o.plot_shock_decomp.q2a=Q{8}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c8_2_40=z; P.c8_2_40_ss=ss; catch e, disp(['PROBE c8_2_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=0;
  if 8>0, o.plot_shock_decomp.q2a=Q{8}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c8_3_0=z; P.c8_3_0_ss=ss; catch e, disp(['PROBE c8_3_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=28;
  if 8>0, o.plot_shock_decomp.q2a=Q{8}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c8_3_28=z; P.c8_3_28_ss=ss; catch e, disp(['PROBE c8_3_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=30;
  if 8>0, o.plot_shock_decomp.q2a=Q{8}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c8_3_30=z; P.c8_3_30_ss=ss; catch e, disp(['PROBE c8_3_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=40;
  if 8>0, o.plot_shock_decomp.q2a=Q{8}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c8_3_40=z; P.c8_3_40_ss=ss; catch e, disp(['PROBE c8_3_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=0;
  if 9>0, o.plot_shock_decomp.q2a=Q{9}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c9_1_0=z; P.c9_1_0_ss=ss; catch e, disp(['PROBE c9_1_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=28;
  if 9>0, o.plot_shock_decomp.q2a=Q{9}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c9_1_28=z; P.c9_1_28_ss=ss; catch e, disp(['PROBE c9_1_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=30;
  if 9>0, o.plot_shock_decomp.q2a=Q{9}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c9_1_30=z; P.c9_1_30_ss=ss; catch e, disp(['PROBE c9_1_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=40;
  if 9>0, o.plot_shock_decomp.q2a=Q{9}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c9_1_40=z; P.c9_1_40_ss=ss; catch e, disp(['PROBE c9_1_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=0;
  if 9>0, o.plot_shock_decomp.q2a=Q{9}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c9_2_0=z; P.c9_2_0_ss=ss; catch e, disp(['PROBE c9_2_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=28;
  if 9>0, o.plot_shock_decomp.q2a=Q{9}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c9_2_28=z; P.c9_2_28_ss=ss; catch e, disp(['PROBE c9_2_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=30;
  if 9>0, o.plot_shock_decomp.q2a=Q{9}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c9_2_30=z; P.c9_2_30_ss=ss; catch e, disp(['PROBE c9_2_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=40;
  if 9>0, o.plot_shock_decomp.q2a=Q{9}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c9_2_40=z; P.c9_2_40_ss=ss; catch e, disp(['PROBE c9_2_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=0;
  if 9>0, o.plot_shock_decomp.q2a=Q{9}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c9_3_0=z; P.c9_3_0_ss=ss; catch e, disp(['PROBE c9_3_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=28;
  if 9>0, o.plot_shock_decomp.q2a=Q{9}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c9_3_28=z; P.c9_3_28_ss=ss; catch e, disp(['PROBE c9_3_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=30;
  if 9>0, o.plot_shock_decomp.q2a=Q{9}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c9_3_30=z; P.c9_3_30_ss=ss; catch e, disp(['PROBE c9_3_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=40;
  if 9>0, o.plot_shock_decomp.q2a=Q{9}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c9_3_40=z; P.c9_3_40_ss=ss; catch e, disp(['PROBE c9_3_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=0;
  if 10>0, o.plot_shock_decomp.q2a=Q{10}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c10_1_0=z; P.c10_1_0_ss=ss; catch e, disp(['PROBE c10_1_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=28;
  if 10>0, o.plot_shock_decomp.q2a=Q{10}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c10_1_28=z; P.c10_1_28_ss=ss; catch e, disp(['PROBE c10_1_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=30;
  if 10>0, o.plot_shock_decomp.q2a=Q{10}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c10_1_30=z; P.c10_1_30_ss=ss; catch e, disp(['PROBE c10_1_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=40;
  if 10>0, o.plot_shock_decomp.q2a=Q{10}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c10_1_40=z; P.c10_1_40_ss=ss; catch e, disp(['PROBE c10_1_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=0;
  if 10>0, o.plot_shock_decomp.q2a=Q{10}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c10_2_0=z; P.c10_2_0_ss=ss; catch e, disp(['PROBE c10_2_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=28;
  if 10>0, o.plot_shock_decomp.q2a=Q{10}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c10_2_28=z; P.c10_2_28_ss=ss; catch e, disp(['PROBE c10_2_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=30;
  if 10>0, o.plot_shock_decomp.q2a=Q{10}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c10_2_30=z; P.c10_2_30_ss=ss; catch e, disp(['PROBE c10_2_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=40;
  if 10>0, o.plot_shock_decomp.q2a=Q{10}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c10_2_40=z; P.c10_2_40_ss=ss; catch e, disp(['PROBE c10_2_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=0;
  if 10>0, o.plot_shock_decomp.q2a=Q{10}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c10_3_0=z; P.c10_3_0_ss=ss; catch e, disp(['PROBE c10_3_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=28;
  if 10>0, o.plot_shock_decomp.q2a=Q{10}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c10_3_28=z; P.c10_3_28_ss=ss; catch e, disp(['PROBE c10_3_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=30;
  if 10>0, o.plot_shock_decomp.q2a=Q{10}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c10_3_30=z; P.c10_3_30_ss=ss; catch e, disp(['PROBE c10_3_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=40;
  if 10>0, o.plot_shock_decomp.q2a=Q{10}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c10_3_40=z; P.c10_3_40_ss=ss; catch e, disp(['PROBE c10_3_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=0;
  if 11>0, o.plot_shock_decomp.q2a=Q{11}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c11_1_0=z; P.c11_1_0_ss=ss; catch e, disp(['PROBE c11_1_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=28;
  if 11>0, o.plot_shock_decomp.q2a=Q{11}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c11_1_28=z; P.c11_1_28_ss=ss; catch e, disp(['PROBE c11_1_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=30;
  if 11>0, o.plot_shock_decomp.q2a=Q{11}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c11_1_30=z; P.c11_1_30_ss=ss; catch e, disp(['PROBE c11_1_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.vintage=40;
  if 11>0, o.plot_shock_decomp.q2a=Q{11}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c11_1_40=z; P.c11_1_40_ss=ss; catch e, disp(['PROBE c11_1_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=0;
  if 11>0, o.plot_shock_decomp.q2a=Q{11}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c11_2_0=z; P.c11_2_0_ss=ss; catch e, disp(['PROBE c11_2_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=28;
  if 11>0, o.plot_shock_decomp.q2a=Q{11}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c11_2_28=z; P.c11_2_28_ss=ss; catch e, disp(['PROBE c11_2_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=30;
  if 11>0, o.plot_shock_decomp.q2a=Q{11}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c11_2_30=z; P.c11_2_30_ss=ss; catch e, disp(['PROBE c11_2_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=2; o.plot_shock_decomp.vintage=40;
  if 11>0, o.plot_shock_decomp.q2a=Q{11}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c11_2_40=z; P.c11_2_40_ss=ss; catch e, disp(['PROBE c11_2_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=0;
  if 11>0, o.plot_shock_decomp.q2a=Q{11}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c11_3_0=z; P.c11_3_0_ss=ss; catch e, disp(['PROBE c11_3_0: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=28;
  if 11>0, o.plot_shock_decomp.q2a=Q{11}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c11_3_28=z; P.c11_3_28_ss=ss; catch e, disp(['PROBE c11_3_28: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=30;
  if 11>0, o.plot_shock_decomp.q2a=Q{11}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c11_3_30=z; P.c11_3_30_ss=ss; catch e, disp(['PROBE c11_3_30: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=3; o.plot_shock_decomp.vintage=40;
  if 11>0, o.plot_shock_decomp.q2a=Q{11}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.c11_3_40=z; P.c11_3_40_ss=ss; catch e, disp(['PROBE c11_3_40: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.flip=1;
  if 1>0, o.plot_shock_decomp.q2a=Q{1}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.flip=z; P.flip_ss=ss; catch e, disp(['PROBE flip: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
o=options_; o.plot_shock_decomp.type='aoa'; o.plot_shock_decomp.realtime=1; o.plot_shock_decomp.flip=1; o.plot_shock_decomp.diff=1;
  if 5>0, o.plot_shock_decomp.q2a=Q{5}; o.plot_shock_decomp.q2a.qname='y'; else, o.plot_shock_decomp.q2a=0; end
  try, [z,ss]=plot_shock_decomposition(M_,oo_,o,{'y'},true); P.flip5=z; P.flip5_ss=ss; catch e, disp(['PROBE flip5: ' e.message]); for s=e.stack(1:min(4,end))', fprintf('PROBE   %s:%d\n', s.name, s.line); end; end
oo_.probe=P;
