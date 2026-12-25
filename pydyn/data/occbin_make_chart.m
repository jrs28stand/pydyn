function occbin_make_chart(titlelist,legendlist,figlabel,ylabels,data_series)
% +occbin/make_chart.m of Dynare 7.2, run by pydyn's interpreter so that its figures are recorded like those of the
% .mod file's own graphics calls.  Original authors: Luca Guerrieri and Matteo Iacoviello (OccBin toolkit, public domain;
% cite Guerrieri and Iacoviello, 2015, Journal of Monetary Economics 70, 22-38); adapted for Dynare by Dynare Team.
titlelist = char(strrep(cellstr(titlelist),'_','.'));
ndsets=size(data_series,3);
nperiods = size(data_series,1);
xvalues = (1:nperiods)';
nvars = size(titlelist,1);
% the grid of pltorg.m: 3 x 3 per figure, a smaller one for the last figure
nstar = 9;
nbplt = ceil(nvars/nstar);
small_r = [1 2 3 2 3 3 3 3 3];
small_c = [1 1 1 2 2 2 3 3 3];
if nvars <= nstar
    nr = small_r(nvars); nc = small_c(nvars); lr = 0; lc = 0;
else
    nr = 3; nc = 3;
    rest = nvars - (nbplt-1)*nstar;
    lr = small_r(rest); lc = small_c(rest);
    if rest == nstar
        lr = 3; lc = 3;
    end
end
style_cell={'k','r','b','g','c','y'};
for fig = 1:nbplt
    figure('Name',[figlabel, ', Figure ' int2str(fig)]);
    for plt = 1:nstar
        h1=NaN(ndsets);
        if fig==nbplt && ~lr==0
            subplot(lr,lc,plt);
        else
            subplot(nr,nc,plt);
        end
        for data_set_iter=1:ndsets
            h1(data_set_iter)=plot(xvalues,data_series(:,(fig-1)*nstar+plt,data_set_iter),style_cell{1+mod(data_set_iter-1,length(style_cell))},'linewidth',2);
            hold on
        end
        grid on
        max_y = max(max(data_series(:,(fig-1)*nstar+plt,:)));
        min_y = min(min(data_series(:,(fig-1)*nstar+plt,:)));
        y_bottom = min_y - .01*abs(min_y);
        y_top = max_y + 0.01*abs(max_y);
        if y_bottom==y_top
            y_top=y_bottom+1;
        end
        axis([1 nperiods y_bottom y_top])
        if plt==1
            if numel(strvcat(legendlist(1,:)))
                legend(cellstr(legendlist),'Location','Northwest','Fontsize',8);
            end
        end
        title(titlelist(plt,:),'Fontsize',11);
        ylabel(ylabels(plt,:))
        if nvars==(fig-1)*nstar+plt
            break
        end
    end
end
end
