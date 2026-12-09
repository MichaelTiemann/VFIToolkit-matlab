function options=setupGEnewprice3_shooting(options,GeneralEqmEqns,PriceParamNames,N_i,PricePathSizeVec,N_j)
% Can be used for stationary general eqm, or for general eqm transition paths
% For stationary eqm:
%    input GEPriceParamNames for PriceParamNames
%    input heteroagentoptions for options
% For transition paths:
%    input PricePathNames for PriceParamNames
%    input transpathoptions for options
%
% N_i, PricePathSizeVec and N_j are optional inputs, only needed when some general eqm eqns are more than one
% condition: those that depend on permanent type (options.GEptype, a vector of 1s and 0s) are N_i conditions, those
% that depend on age (options.GE_by_age, a vector of 1s and 0s, FHorz) are N_j conditions, and those that depend on
% both are N_i*N_j (permanent type as the outer index). PricePathSizeVec is the [start;end] columns of each price.
% Input N_i=1 when there are no permanent types, and N_j is only needed with GE_by_age.

% Note: order of rows in the output options.GEnewprice3.howtoupdate will
% follow the order of PriceParamNames, as it will be used to update the
% prices.

GEeqnNames=fieldnames(GeneralEqmEqns);
nGeneralEqmEqns=length(GEeqnNames);

%% Set up GEnewprice==3 (if relevant)
shootingfield=''; % the field holding howtoupdate when it is not GEnewprice3: 'fminalgo5' or 'fminalgo9' (stationary eqm), or 'GEnewprice2' (transition path)
if isfield(options,'fminalgo') && options.fminalgo==5 % fminalgo5 is stationary shooting
    shootingfield='fminalgo5';
    options.GEnewprice3=options.fminalgo5;
elseif isfield(options,'fminalgo') && options.fminalgo==9 % fminalgo9 (Anderson accel.) accelerates the same shooting map
    shootingfield='fminalgo9';
    options.GEnewprice3=options.fminalgo9;
elseif isfield(options,'GEnewprice') && options.GEnewprice==2 && isfield(options,'GEnewprice2') % transition path Anderson accel., again accelerating the same shooting map. The isfield() is so that the families where GEnewprice=2 is not implemented yet still fall through to the return below, and give their own 'not implemented' message rather than one about a missing field
    shootingfield='GEnewprice2';
    options.GEnewprice3=options.GEnewprice2;
elseif options.GEnewprice~=3
    return % Not being used
end

oldpathweightexisted=isfield(options,'oldpathweight'); % so that the clean up at the end only removes it if it was put there by the line below
if ~isfield(options,'oldpathweight')
    options.oldpathweight=0; % Not actually used for anything
end

options.weightscheme=0;

if ~isfield(options,'updateaccuracycutoff')
    options.updateaccuracycutoff=0; % No cut-off (only changes in the price larger in magnitude that this will be made (can be set to, e.g., 10^(-6) to help avoid changes at overly high precision))
end

if ~isstruct(GeneralEqmEqns)
    error('Cannot call this unless GeneralEqmEqns is struct')
end

if size(options.GEnewprice3.howtoupdate,2)~=4
    error('options.GEnewprice3.howtoupdate should have 4 columns: GECondnName, Price name, add, factor')
end
if size(options.GEnewprice3.howtoupdate,1)~=nGeneralEqmEqns
    error('options.GEnewprice3.howtoupdate should have ones row for each general eqm eqn')
end

% Additional factors: options.GEnewprice3.additionalfactor=[f_add,t1_add,t2_add] ramps the update
% factors over the shooting iterations. The factor in howtoupdate column 4 is used as it is on
% iterations 1 to t1_add, then goes linearly from that to f_add times it over iterations t1_add to
% t2_add, and stays at f_add times it from t2_add on. Given as a single [f_add,t1_add,t2_add] row
% used for every price, or with one row for each row of howtoupdate.
% Rolled into howtoupdate as columns 5, 6 and 7 here, while the rows are still in the order the user
% gave them, so that the reordering (and, for ptype, the row expansion) below carries them along
% with the factor they belong to.
if ~isfield(options.GEnewprice3,'additionalfactor')
    options.GEnewprice3.additionalfactor=[1,1,2]; % the no-op: f_add=1 leaves the factor alone
end
if size(options.GEnewprice3.additionalfactor,2)~=3
    error('options.GEnewprice3.additionalfactor should have three columns: [f_add,t1_add,t2_add]')
end
if size(options.GEnewprice3.additionalfactor,1)==1
    options.GEnewprice3.additionalfactor=repmat(options.GEnewprice3.additionalfactor,nGeneralEqmEqns,1);
end
if size(options.GEnewprice3.additionalfactor,1)~=nGeneralEqmEqns
    error('options.GEnewprice3.additionalfactor should have one row, or one row for each general eqm eqn')
end
if any(~isfinite(options.GEnewprice3.additionalfactor),'all')
    error('options.GEnewprice3.additionalfactor must be finite')
end
if any(options.GEnewprice3.additionalfactor(:,2)<1) || any(mod(options.GEnewprice3.additionalfactor(:,2),1)~=0)
    error('options.GEnewprice3.additionalfactor: t1_add (the second column) must be an integer of at least 1, as the shooting iterations are numbered from 1')
end
if any(options.GEnewprice3.additionalfactor(:,3)<=options.GEnewprice3.additionalfactor(:,2)) || any(mod(options.GEnewprice3.additionalfactor(:,3),1)~=0)
    error('options.GEnewprice3.additionalfactor: t2_add (the third column) must be an integer strictly greater than t1_add, as the ramp runs over iterations t1_add to t2_add')
end
% Anderson acceleration accelerates a FIXED point map p<-G(p), and a factor that changes from one
% iteration to the next makes G time-varying, so the acceleration would no longer be solving the
% problem it assumes. f_add=1 is the identity, so only an actual ramp is rejected here.
if (strcmp(shootingfield,'fminalgo9') || strcmp(shootingfield,'GEnewprice2')) && any(options.GEnewprice3.additionalfactor(:,1)~=1)
    error('%s.additionalfactor: the additional-factor ramp cannot be used with Anderson acceleration, as Anderson builds its step from the history of iterates and so needs the same fixed-point map at every iteration',shootingfield)
end
options.GEnewprice3.howtoupdate(:,5)=num2cell(options.GEnewprice3.additionalfactor(:,1)); % f_add
options.GEnewprice3.howtoupdate(:,6)=num2cell(options.GEnewprice3.additionalfactor(:,2)); % t1_add
options.GEnewprice3.howtoupdate(:,7)=num2cell(options.GEnewprice3.additionalfactor(:,3)); % t2_add

%% How many conditions each general eqm eqn has, and how many columns each price has
% A general eqm eqn that depends on permanent type (options.GEptype) is N_i conditions, one that depends on age
% (options.GE_by_age, FHorz) is N_j conditions, and one that depends on both is N_i*N_j conditions, with permanent
% type as the outer index (N_i blocks of N_j). The price it is paired with in howtoupdate has the same number of
% columns, in the same order, and PricePathSizeVec gives the [start;end] columns of each price. So the update
% just maps the columns of each eqn, as a block, onto the columns of its price.
% Local copies, so that options does not gain a GEptype or GE_by_age field it did not have
GEptypevec=zeros(1,nGeneralEqmEqns);
if isfield(options,'GEptype')
    GEptypevec=options.GEptype;
end
GEbyagevec=zeros(1,nGeneralEqmEqns);
if isfield(options,'GE_by_age')
    GEbyagevec=options.GE_by_age;
end

if any(GEptypevec==1) || any(GEbyagevec==1)
    % Number of conditions of each general eqm eqn
    GEeqnwidths=ones(1,nGeneralEqmEqns);
    for gg=1:nGeneralEqmEqns
        if GEptypevec(gg)==1
            GEeqnwidths(gg)=GEeqnwidths(gg)*N_i;
        end
        if GEbyagevec(gg)==1
            GEeqnwidths(gg)=GEeqnwidths(gg)*N_j;
        end
    end
    nGeneralEqmEqns_acrosswidths=sum(GEeqnwidths);

    % The price paired with each eqn (in howtoupdate) must have as many columns as the eqn has conditions
    GEeqnprice=zeros(1,nGeneralEqmEqns); % index of the price paired with each eqn
    for gg=1:nGeneralEqmEqns
        for jj=1:size(options.GEnewprice3.howtoupdate,1)
            if strcmp(options.GEnewprice3.howtoupdate{jj,1},GEeqnNames{gg})
                for pp=1:length(PriceParamNames)
                    if strcmp(options.GEnewprice3.howtoupdate{jj,2},PriceParamNames{pp})
                        GEeqnprice(gg)=pp;
                    end
                end
            end
        end
        if GEeqnprice(gg)==0
            error('options.GEnewprice3.howtoupdate: the general eqm eqn %s is not paired with any of the prices',GEeqnNames{gg})
        end
        pp=GEeqnprice(gg);
        if PricePathSizeVec(2,pp)-PricePathSizeVec(1,pp)+1~=GEeqnwidths(gg)
            error('The general eqm eqn %s has %i conditions (N_i if it depends on permanent type, N_j if it depends on age, N_i*N_j if both), but the price it updates (in howtoupdate), %s, has %i columns; they must be the same',GEeqnNames{gg},GEeqnwidths(gg),PriceParamNames{pp},PricePathSizeVec(2,pp)-PricePathSizeVec(1,pp)+1)
        end
    end

    % One row of howtoupdate for each column of the prices, in price order (so a price with N columns gets N copies of its row)
    temp=options.GEnewprice3.howtoupdate;
    pp_c=0;
    for pp=1:length(PriceParamNames)
        rowfound=0;
        for jj=1:size(temp,1)
            if strcmp(temp{jj,2},PriceParamNames{pp}) % Names match
                rowfound=1;
                for cc=1:(PricePathSizeVec(2,pp)-PricePathSizeVec(1,pp)+1)
                    pp_c=pp_c+1;
                    options.GEnewprice3.howtoupdate{pp_c,1}=temp{jj,1};
                    options.GEnewprice3.howtoupdate{pp_c,2}=temp{jj,2};
                    options.GEnewprice3.howtoupdate{pp_c,3}=temp{jj,3};
                    options.GEnewprice3.howtoupdate{pp_c,4}=temp{jj,4};
                    options.GEnewprice3.howtoupdate{pp_c,5}=temp{jj,5};
                    options.GEnewprice3.howtoupdate{pp_c,6}=temp{jj,6};
                    options.GEnewprice3.howtoupdate{pp_c,7}=temp{jj,7};
                end
            end
        end
        if rowfound==0
            error('options.GEnewprice3.howtoupdate: no row gives an update rule for the price %s',PriceParamNames{pp})
        end
    end
    if pp_c~=nGeneralEqmEqns_acrosswidths
        error('options.GEnewprice3.howtoupdate does not fit with GeneralEqmEqns (different number of conditions, counting N_i for each eqn in GEptype, N_j for each in GE_by_age) \n')
    end

    options.GEnewprice3.add=[options.GEnewprice3.howtoupdate{:,3}];
    options.GEnewprice3.factor=[options.GEnewprice3.howtoupdate{:,4}];
    options.GEnewprice3.f_add=[options.GEnewprice3.howtoupdate{:,5}];
    options.GEnewprice3.t1_add=[options.GEnewprice3.howtoupdate{:,6}];
    options.GEnewprice3.t2_add=[options.GEnewprice3.howtoupdate{:,7}];
    options.GEnewprice3.keepold=ones(size(options.GEnewprice3.factor));
    tempweight=options.oldpathweight;
    options.oldpathweight=zeros(size(options.GEnewprice3.factor));
    for ii=1:length(options.GEnewprice3.factor)
        if options.GEnewprice3.factor(ii)==Inf
            if options.GEnewprice3.f_add(ii)~=1
                error('options.GEnewprice3.howtoupdate row %i: factor (column 4) is Inf, so the price is replaced outright rather than stepped toward, and there is no step for f_add (column 5) to scale. Leave f_add at 1 on this row.',ii)
            end
            options.GEnewprice3.factor(ii)=1;
            options.GEnewprice3.keepold(ii)=0;
            options.oldpathweight(ii)=tempweight;
        end
    end

    % permute(c) is the condition (column of the general eqm conditions, which are in eqn order) that updates column c
    % of the prices (which are in price order). Note: prices=GEcond(permute)
    options.GEnewprice3.permute=zeros(nGeneralEqmEqns_acrosswidths,1);
    gg_c=0;
    for gg=1:nGeneralEqmEqns
        pp=GEeqnprice(gg);
        options.GEnewprice3.permute(PricePathSizeVec(1,pp):PricePathSizeVec(2,pp))=gg_c+(1:1:GEeqnwidths(gg));
        gg_c=gg_c+GEeqnwidths(gg);
    end

else % Every general eqm eqn is one condition, and every price one column

    % Need to make sure that order of rows in options.GEnewprice3.howtoupdate
    % Is same as order of PriceParamNames
    % I do this by just reordering rows of options.GEnewprice3.howtoupdate
    temp=options.GEnewprice3.howtoupdate;
    rowfound=zeros(length(PriceParamNames),1);
    for pp=1:length(PriceParamNames)
        for jj=1:size(temp,1)
            if strcmp(temp{jj,2},PriceParamNames{pp}) % Names match: column 2 of howtoupdate is the price name, as in the branch above
                options.GEnewprice3.howtoupdate{pp,1}=temp{jj,1}; % general eqm eqn name
                options.GEnewprice3.howtoupdate{pp,2}=temp{jj,2}; % general eqm price name
                options.GEnewprice3.howtoupdate{pp,3}=temp{jj,3}; % add(/subtract)
                options.GEnewprice3.howtoupdate{pp,4}=temp{jj,4}; % factor
                options.GEnewprice3.howtoupdate{pp,5}=temp{jj,5}; % f_add
                options.GEnewprice3.howtoupdate{pp,6}=temp{jj,6}; % t1_add
                options.GEnewprice3.howtoupdate{pp,7}=temp{jj,7}; % t2_add
                rowfound(pp)=1;
            end
        end
    end
    if any(rowfound==0)
        error('options.GEnewprice3.howtoupdate: no row gives an update rule for the price %s',PriceParamNames{find(rowfound==0,1)})
    end

    options.GEnewprice3.add=[options.GEnewprice3.howtoupdate{:,3}];
    options.GEnewprice3.factor=[options.GEnewprice3.howtoupdate{:,4}];
    options.GEnewprice3.f_add=[options.GEnewprice3.howtoupdate{:,5}];
    options.GEnewprice3.t1_add=[options.GEnewprice3.howtoupdate{:,6}];
    options.GEnewprice3.t2_add=[options.GEnewprice3.howtoupdate{:,7}];
    options.GEnewprice3.keepold=ones(size(options.GEnewprice3.factor));
    tempweight=options.oldpathweight;
    options.oldpathweight=zeros(size(options.GEnewprice3.factor));
    for ii=1:length(options.GEnewprice3.factor)
        if options.GEnewprice3.factor(ii)==Inf
            if options.GEnewprice3.f_add(ii)~=1
                error('options.GEnewprice3.howtoupdate row %i: factor (column 4) is Inf, so the price is replaced outright rather than stepped toward, and there is no step for f_add (column 5) to scale. Leave f_add at 1 on this row.',ii)
            end
            options.GEnewprice3.factor(ii)=1;
            options.GEnewprice3.keepold(ii)=0;
            options.oldpathweight(ii)=tempweight;
        end
    end
    if ~(size(options.GEnewprice3.howtoupdate,1)==nGeneralEqmEqns) % Note: inputs were already tested
        error('options.GEnewprice3.howtoupdate does not fit with GeneralEqmEqns (number of rows is different to the number of GeneralEqmEqns fields) \n')
    end
    % Create 'permute' which is used to reorder the vector of GEcondn values to have same order as the PriceParamNames
    % Note: prices=GEcond(permute)
    options.GEnewprice3.permute=zeros(size(options.GEnewprice3.howtoupdate,1),1);
    for pp=1:length(PriceParamNames) % number of rows is the number of prices (and number of GE conditions)
        for gg=1:length(GEeqnNames)
            if strcmp(options.GEnewprice3.howtoupdate{pp,1},GEeqnNames{gg})
                options.GEnewprice3.permute(pp)=gg;
            end
        end
    end

end


%% If howtoupdate came from somewhere other than GEnewprice3, write the output back into that field
% (fminalgo5 or fminalgo9 for stationary general eqm, GEnewprice2 for the transition path)
if ~isempty(shootingfield)
    options.(shootingfield)=options.GEnewprice3;
    options=rmfield(options,'GEnewprice3');
    if oldpathweightexisted==0
        options=rmfield(options,'oldpathweight'); % it is not used for anything, and for stationary general eqm it has no business being in heteroagentoptions
    end
end



end