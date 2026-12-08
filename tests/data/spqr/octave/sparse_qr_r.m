d=load('c.mat'); R=cell(1,numel(d.S)); for k=1:numel(d.S), [~,r]=qr(d.S{k}); R{k}=r; end; save('-v7','o.mat','R');
