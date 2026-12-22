// nks_o*.mod in OccBin form (two constraints, smoothing on the bounded rate, correlated shocks).
var c pi R Rn a s z sn;
varexo e u;
parameters beta kappa phi phiy rho sig ir slb;
beta = 0.995; kappa = 0.1; phi = 1.5; phiy = 0.25; rho = 0.8; sig = 0.004; ir = 0.6; slb = 0.999;
model;
    1 / c = beta * exp( a ) * R / ( c(+1) * pi(+1) );
    ( pi - 1 ) * pi = beta * ( pi(+1) - 1 ) * pi(+1) + kappa * ( c - 1 ) + 0.05 * ( s - 1 ) + z;
    Rn = ( 1 / beta ) ^ ( 1 - ir ) * R(-1) ^ ir * ( pi ^ phi * c ^ phiy ) ^ ( 1 - ir );
    [name='zlb', relax='zlb']
    R = Rn;
    [name='zlb', bind='zlb']
    R = 1;
    sn = c ^ 0.5;
    [name='sfloor', relax='sfloor']
    s = sn;
    [name='sfloor', bind='sfloor']
    s = slb;
    a = rho * a(-1) + sig * e;
    z = 0.5 * z(-1) + 0.001 * u;
end;
occbin_constraints;
name 'zlb'; bind Rn < 1; relax Rn >= 1;
name 'sfloor'; bind sn < slb; relax sn >= slb;
end;
steady_state_model;
    c = 1; pi = 1; Rn = 1 / beta; R = 1 / beta; a = 0; s = 1; sn = 1; z = 0;
end;
shocks; var e = 1; var u = 1; corr e, u = 0.3; end;
steady; check;
