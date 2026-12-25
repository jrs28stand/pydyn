// Every element and option of the report builder; the .tex files Octave's Dynare 7.2 writes are in cases_ref/.
var y;
varexo e;
model;
y = 0.5*y(-1) + e;
end;
shocks;
var e; stderr 1;
end;

t = (1:14)';
X = [round(1000*sin(t))/300, round(1000*cos(t/2))/700, t/7 - 1];
X(3,1) = NaN;
X(5,2) = 0;
q = dseries(X, 2001Q2, {'out_gap'; 'infl_rate'; 'trend'});
m = dseries([t, -t/3], 2001M11, {'m1'; 'm2'});
a = dseries([t(1:5)*1.5, t(1:5)-3], 2001Y, {'a_one'; 'a_two'});
z = dseries(zeros(14,1), 2001Q2, {'nil'});

% case 1: report, page, section, paragraph and vspace options
r = report('directory', 'c1', 'title', 'A Title: 100\% of it', 'orientation', 'landscape', 'paper', 'letter', 'margin', 1, ...
           'marginUnit', 'in', 'fileName', 'mine.tex', 'showDate', false, 'header', '\usepackage{amsmath}', ...
           'reportDirName', 'parts', 'showOutput', false, 'maketoc', true);
r.addPage('title', {'One', 'Two is a longer subtitle'}, 'titleFormat', '\Huge', 'footnote', {'first note', 'second\_note'}, ...
          'setPageNumber', 7, 'removeHeaderAndFooter', true);
r.addSection('cols', 1, 'height', '0.4\textheight');
r.addVspace('number', 3, 'hline', 2);
r.addSection();
r.addParagraph('text', 'Some text.', 'heading', 'A heading', 'indent', false);
r.addParagraph('text', 'Two balanced columns.', 'cols', 2, 'heading', 'Heading over both');
r.addParagraph('text', 'Unbalanced.', 'cols', 3, 'balancedCols', false);
r.addSection('cols', 2);
r.addPage('title', 'Truncated title', 'titleTruncate', 5, 'orientation', 'portrait', 'paper', 'a4');
r.addPage();
r.write();

r = report('directory', 'c1b', 'title', 'Dated', 'maketoc', true);
r.addPage('footnote', 'single');
r.addPage('latex', 'Raw \LaTeX{} 100\% page', 'pageDirName', 'raw');
r.write();

% case 2: graph options
r = report('directory', 'c2', 'showOutput', false);
r.addPage('title', 'Graphs');
r.addSection('cols', 3);
r.addGraph('data', q, 'seriesToUse', {'trend', 'out_gap'}, 'title', {'Line one', 'Line two'}, 'titleFormat', '\Large', ...
           'titleFontSize', 'small', 'ylabel', 'why', 'xlabel', 'ex', 'axisShape', 'L', 'graphName', 'first.tex', ...
           'graphDirName', 'figs', 'xrange', 2001Q3:2003Q4, 'xAxisTight', false, 'yrange', [-3, 4.5], ...
           'shade', 2001Q3:2002Q1, 'shadeColor', 'blue!30', 'shadeOpacity', 55, 'showGrid', false, ...
           'showLegend', true, 'legendAt', [0.25, 0.75], 'showLegendBox', true, 'legendOrientation', 'vertical', ...
           'legendFontSize', 'footnotesize', 'showZeroline', true, 'zeroLineColor', 'red', 'tickFontSize', 'tiny', ...
           'width', 3.5, 'height', 2, 'miscTikzPictureOptions', 'xscale=2', 'miscTikzAxisOptions', 'clip=false,', ...
           'writeCSV', true);
r.addGraph('data', q, 'shade', 2003Q1:2004Q3, 'showLegend', true, 'legendLocation', 'outer north east', ...
           'yTickLabelScaled', false, 'yTickLabelPrecision', 3, 'yTickLabelFixed', false, 'yTickLabelZeroFill', false, ...
           'yAxisTight', true);
r.addGraph('data', q, 'shade', 2002Q1:2003Q1, 'xTicks', [1, 4.5, 9], 'xTickLabels', {'A', 'Bee', 'C'}, ...
           'xTickLabelRotation', 30, 'xTickLabelAnchor', 'north');
r.addGraph('data', q, 'xTickLabels', 'ALL');
r.addVspace();
r.addGraph('showGrid', true);
r.addSection('cols', 2);
r.addGraph('showGrid', true);
r.addSeries('data', z);
r.addGraph('title', 'Monthly');
r.addSeries('data', m{'m1'});
r.addSeries('data', m{'m2'}, 'graphShowInLegend', false);
r.addGraph('showLegend', true);
r.addSeries('data', a{'a_one'}, 'graphBar', true, 'graphBarColor', 'red', 'graphBarFillColor', 'gray', 'graphBarWidth', 3, ...
            'graphMiscTikzAddPlotOptions', 'opacity=0.5', 'graphLegendName', 'bars\_here');
r.addSeries('data', a{'a_two'}, 'graphLineColor', 'blue', 'graphLineStyle', 'dotted', 'graphLineWidth', 2, ...
            'graphMarker', 'square*', 'graphMarkerSize', 2.5, 'zeroTol', 0.6);
r.addSeries('data', a{'a_two'}, 'graphMarker', 'o', 'graphMarkerEdgeColor', 'green', 'graphMarkerFaceColor', 'red', ...
            'graphLineStyle', '');
r.addSeries('graphHline', 2.5, 'graphLineColor', 'red');
r.addSeries('graphVline', 2003Y, 'graphLineStyle', 'dashed');
r.addGraph('title', 'Fan');
r.addSeries('data', dseries((1:8)', 2001Q1, 'f1'));
r.addSeries('data', dseries([1;2;3;4;6;8;10;12], 2001Q1, 'f2'), 'graphFanShadeColor', 'red', 'graphFanShadeOpacity', 40);
r.addSeries('data', dseries([1;2;3;4;7;10;13;16], 2001Q1, 'f3'), 'graphFanShadeColor', 'red');
r.write();

% case 3: tables of series
r = report('directory', 'c3', 'showOutput', false);
r.addPage('title', 'Tables');
r.addSection();
r.addTable('data', q, 'title', {'Quarterly', 'two lines'}, 'titleFormat', {'\bfseries', '\small'}, 'showHlines', true, ...
           'vlineAfterEndOfPeriod', true, 'precision', 3);
r.addTable('data', q, 'seriesToUse', {'trend'}, 'range', 2001Q2:2002Q3, 'vlineAfter', {2001Q4, 2002Q2}, ...
           'tableName', 'named.tex', 'tableDirName', 'tabs', 'writeCSV', true);
r.addTable('range', {2001Q2:2002Q4, 2001Y:2003Y}, 'vlineAfter', 2002Q4, 'highlightRows', {'gray!10', 'blue!20'});
r.addSeries('tableSubSectionHeader', 'Group A', 'tableRowColor', 'red!22');
r.addSeries('data', q{'out_gap'}, 'tableDataRhs', a{'a_one'}, 'tableShowMarkers', true, 'tableNaNSymb', '--');
r.addSeries('data', q{'infl_rate'}, 'tableDataRhs', a{'a_two'}, 'tableAlignRight', true, 'tableRowIndent', 2, ...
            'tableShowMarkers', true, 'tableNegColor', 'brown', 'tablePosColor', 'teal', 'tableMarkerLimit', 0.5);
r.addSeries('data', q{'trend'}, 'tableDataRhs', a{'a_two'}, 'tablePrecision', 0, 'zeroTol', 0.3, 'tableRowColor', 'green');
r.addTable('data', a, 'showVlines', true, 'precision', 0);
r.addSeries('data', a{'a_one'}/8, 'tableRowIndent', 1);
r.addTable('data', m, 'range', 2001M11:2002M3, 'vlineAfter', 2001M12);
r.write();

% case 4: tables of data
r = report('directory', 'c4', 'showOutput', false);
r.addPage('title', 'Data');
r.addSection();
r.addTable('title', 'Title of a data table');
r.addData('data', {'x_y', 1.25, NaN; 'b', -0.00000001, 2.675}, 'column_names', {'Name', '', 'Var_2'});
r.addVspace();
r.addSection();
r.addTable('showVlines', true, 'precision', 3);
r.addData('data', [1.0005, -2.5; 1e-7, Inf], 'tableAlignRight', true, 'tableRowIndent', 2, 'tableRowColor', 'gray', ...
          'tableNaNSymb', 'n.a.', 'zeroTol', 1e-3);
r.addTable();
r.addData('data', {NaN, 'z'}, 'tablePrecision', 0, 'tableNaNSymb', 'n.a.');
r.write();

% errors: the same messages as Dynare
r = report('directory', 'c5', 'showOutput', false);
bad = {'r2 = report(''foo'', 1);', 'r2 = report(''margin'', -1);', 'r2 = report(''paper'', ''a5'');', ...
       'r.addSection();', 'r.addPage(''colour'', 1);', 'r.addPage(); r.addGraph();', ...
       'r.addSection(''cols'', 1.5);', 'r.addSection(); r.addSeries();', 'r.addGraph(''shade'', dates(''$2001Q1''));', ...
       'r.addGraph(''legendLocation'', ''middle'');', 'r.addGraph(''xTicks'', [1 2]);', ...
       'r.addGraph(''yrange'', [2 1]);', 'r.addTable(''bogus'', 1);', 'r.addTable(''range'', dates(''$2001Q1''));', ...
       'r.addSection(); r.addParagraph(''text'', ''a''); r.addGraph();', ...
       'r.addSection(''cols'', 2); r.addParagraph(''text'', ''a'');', ...
       'r.addSection(); r.addTable(); r.addData(''data'', 1); r.addData(''data'', 2);'};
for i = 1:length(bad)
    try
        eval(bad{i});
        disp(['CASE ' num2str(i) ': no error']);
    catch err
        disp(['CASE ' num2str(i) ': ' err.message]);
    end
end
