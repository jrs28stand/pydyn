% cd tests/data/dseries_rest && DYNARE=<dynare 7.2>/matlab octave -q reference.m
addpath(getenv('DYNARE'), [getenv('DYNARE') '/dseries/src']);
initialize_dseries_class;
clear
warning('off', 'all'); pkg load io
cases
clear x a b p q r s w d t h h3 o u ans
save -v7 cases.mat
clear
s = dseries(reshape(sin(1:12)+3, 4, 3), dates('1990Q1'), {'a';'b';'c'}); s.tag('u'); s.tag('u', 'b', 'B'); s.tag('u', 'c', 5);
save_default_options('-v7');
s.save('tagged');
o = dseries('tables.xlsx'); xls_data = o.data; xls_names = o.name; xls_tex = o.tex; xls_init = o.init.char;

o = dseries('tables.xlsx', dates('2000M3')); xls_forced = o.init.char;
o = dseries('nodates.xlsx'); nod_data = o.data; nod_names = o.name; nod_init = o.init.char;
global options_
options_.xls_sheet = 'second'; options_.xls_range = 'a1:b3';
assignin('base', 'options_', options_);
o = dseries('tables.xlsx'); sheet_data = o.data; sheet_names = o.name;
clear o s options_ ans
save -v7 files.mat
