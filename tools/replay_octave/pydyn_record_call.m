function pydyn_record_call(fname, args, out)
% Append one call of an unseeded generator (randg, rande, randp ...) to the file named by the environment variable
% PYDYN_REPLAY_RECORD, as one JSON line: {"fn":..., "args":[{"shape":[r,c],"data":[...]} | "string"], "out":{"shape":[..],"data":[..]}}.
% Used by the shadowing randg.m / rande.m next to this file (reference generation only); see docs/REPLAY.md.
file = getenv('PYDYN_REPLAY_RECORD');
if isempty(file)
    return
end
parts = cell(1, numel(args));
for i = 1:numel(args)
    a = args{i};
    if ischar(a)
        parts{i} = ['"' a '"'];
    else
        parts{i} = ['{"shape":' shape_json(size(a)) ',"data":' data_json(a) '}'];
    end
end
line = sprintf('{"fn":"%s","args":[%s],"out":{"shape":%s,"data":%s}}\n', fname, strjoin(parts, ','), shape_json(size(out)), data_json(out));
fid = fopen(file, 'a');
fwrite(fid, line);
fclose(fid);
end

function s = shape_json(sz)
s = ['[' strjoin(arrayfun(@(x) sprintf('%d', x), sz, 'UniformOutput', false), ',') ']'];
end

function s = data_json(a)
a = double(a(:));
if isempty(a)
    s = '[]';
    return
end
c = arrayfun(@(x) sprintf('%.17g', x), a, 'UniformOutput', false);
c(isnan(a)) = {'"NaN"'};
c(isinf(a) & a > 0) = {'"Inf"'};
c(isinf(a) & a < 0) = {'"-Inf"'};
s = ['[' strjoin(c, ',') ']'];
end
