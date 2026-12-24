% "Augmented" Brock Mirman model
% True policy functions and their exact derivatives (ghx,ghu,ghxx,ghxu,ghuu,ghs2,ghxxx,ghxxu,ghxuu,ghuuu,ghxss,ghuss) are computed using Matlab's symbolic toolbox and saved to a mat file
% Created by @wmutschl (Willi Mutschler, willi@mutschler.eu)

% Copyright © 2019-2025 Dynare Team
%
% This file is part of Dynare.
%
% Dynare is free software: you can redistribute it and/or modify
% it under the terms of the GNU General Public License as published by
% the Free Software Foundation, either version 3 of the License, or
% (at your option) any later version.
%
% Dynare is distributed in the hope that it will be useful,
% but WITHOUT ANY WARRANTY; without even the implied warranty of
% MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
% GNU General Public License for more details.
%
% You should have received a copy of the GNU General Public License
% along with Dynare.  If not, see <https://www.gnu.org/licenses/>.


@#define CREATE_SYMBOLIC = 0
@#define ORDER = 3

%define parameter values which are used for calibration and estimated_params block
@#define value_SE_A     = 0.3
@#define value_SE_X     = 0.1
@#define value_SE_Y     = 0.9
@#define value_rho_AX   = 0.4
@#define value_alph     = 0.35
@#define value_betta    = 0.99
@#define value_rhoA     = 0.9
@#define value_sigA     = 0.6
@#define value_sigX     = 0.25
@#define value_Xss      = 1.2
@#define value_dumA     = 2
@#define value_dumK     = 1
@#define value_dumepsA  = 4
@#define value_dumepsX  = 5


%define parameter values which are used for estimated_params block, note that all are different
@#define prior_value_SE_A     = 0.8
@#define prior_value_SE_X     = 0.6
@#define prior_value_SE_Y     = 0.1
@#define prior_value_rho_AX   = 0.1
@#define prior_value_alph     = 0.15
@#define prior_value_betta    = 0.92
@#define prior_value_rhoA     = 0.3
@#define prior_value_sigA     = 0.3
@#define prior_value_sigX     = 0.15
@#define prior_value_Xss      = 1.1
@#define prior_value_dumA     = 2
@#define prior_value_dumK     = 1
@#define prior_value_dumepsA  = 5
@#define prior_value_dumepsX  = 6

var Y X K C A W Z; %note that declaration order is different from DR order on purpose
varobs C K A;
varexo epsA epsX epsY;
parameters alph betta rhoA sigA sigX Xss dumA dumK dumepsA dumepsX;

%Calibration
alph    = @{value_alph};
betta   = @{value_betta};
rhoA    = @{value_rhoA};
sigA    = @{value_sigA};
sigX    = @{value_sigX};
Xss     = @{value_Xss};
dumA    = @{value_dumA};
dumK    = @{value_dumK};
dumepsA = @{value_dumepsA};
dumepsX = @{value_dumepsX};

model;
%this is original Brock-Mirman model equations with AR(1) shock
C^(-1) = alph*betta*C(+1)^(-1)*A(+1)*K^(alph-1);
K = A*K(-1)^alph - C;
log(A) = rhoA*log(A(-1)) + sigA*epsA;
Y = A*K(-1)^alph + epsY;
%augmented auxiliary equations to get nonzero ghs2, ghxss and ghuss, they have no economic meaning
log(X) = log(Xss) + sigX*epsX;
W = X(+1)*exp(dumA*A(-1))*exp(dumK*K(-1)); %this will get a nonzero ghs2 and ghxss
Z = X(+1)*exp(dumepsA*epsA)*exp(dumepsX*epsX); %this will get a nonzero ghs2 and ghuss
end;

shocks;
var epsA = (@{value_SE_A})^2;
var epsX = (@{value_SE_X})^2;
var epsA, epsX = @{value_rho_AX}*@{value_SE_A}*@{value_SE_X};
var epsY = (@{value_SE_Y})^2;
end;

steady_state_model;
X = Xss;
A = 1;
K = (alph*betta*A)^(1/(1-alph));
C = A*K^alph-K;
Y = A*K^alph;
W = Xss*exp(dumA*A)*exp(dumK*K);
Z = Xss*exp(dumepsA*0)*exp(dumepsX*0);
end;

estimated_params;%note that the parameter ordering is different than declaration order
rhoA,            normal_pdf, @{prior_value_rhoA},    0.1;
betta,           normal_pdf, @{prior_value_betta},   0.1;
alph,            normal_pdf, @{prior_value_alph},    0.1;
corr epsA, epsX, normal_pdf, @{prior_value_rho_AX},  0.1;
sigA,            normal_pdf, @{prior_value_sigA},    0.1;
stderr epsA,     normal_pdf, @{prior_value_SE_A},    0.1;
stderr epsX,     normal_pdf, @{prior_value_SE_X},    0.1;
stderr epsY,     normal_pdf, @{prior_value_SE_Y},    0.1;
sigX,            normal_pdf, @{prior_value_sigX},    0.1;
Xss,             normal_pdf, @{prior_value_Xss},     0.1;
dumepsX,         normal_pdf, @{prior_value_dumepsX}, 0.1;
dumK,            normal_pdf, @{prior_value_dumK},    0.1;
dumepsA,         normal_pdf, @{prior_value_dumepsA}, 0.1;
dumA,            normal_pdf, @{prior_value_dumA},    0.1;
end;

%save calibration parameters as these get overwritten through stoch_simul and identification command
calib_params = M_.params;
calib_Sigma_e = M_.Sigma_e;

stoch_simul(order=@{ORDER},nograph,irf=0,periods=0);
