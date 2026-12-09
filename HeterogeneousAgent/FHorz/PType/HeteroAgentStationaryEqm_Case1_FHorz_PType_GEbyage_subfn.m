function GeneralEqmConditions=HeteroAgentStationaryEqm_Case1_FHorz_PType_GEbyage_subfn(GEpricesvec, PTypeStructure, Parameters, GeneralEqmEqns,  GeneralEqmEqnsCell, GeneralEqmEqnParamNames,GEPriceParamNames, AggVarNames, nGEprices, GEpriceindexes, GEprice_ptype, heteroagentoptions)
% Version of HeteroAgentStationaryEqm_Case1_FHorz_PType_GEptype_subfn for when some general eqm eqns depend on age
% (heteroagentoptions.GE_by_age) and/or some general eqm prices are N_j-by-1 (depend on age), with or without some
% that depend on permanent type (heteroagentoptions.GEptype). Differences from the GEptype subfn:
%  - a price is (GEprice_ptype?N_i:1) blocks of (1 or N_j) elements of GEpricesvec, ptype as the outer index, and each
%    ptype gets its own block (a price that does not depend on ptype is the same block for every ptype)
%  - a GE_by_age eqn is evaluated with every input passed whole, as a row (so a column age-dependent parameter and a
%    row price cannot silently broadcast to N_j-by-N_j), and returns N_j conditions (per ptype if also in GEptype,
%    using the '_name' inputs, as the GEptype eqns do)
%  - the conditions of an eqn are (GEptype?N_i:1)*(GE_by_age?N_j:1) consecutive elements, in eqn order, ptype as the outer index
% The age weights can be a general eqm price: StationaryDist reads them from the Parameters of each ptype, which hold
% that ptype's block of the price.

N_i=PTypeStructure.N_i;
N_j=PTypeStructure.(PTypeStructure.Names_i{1}).N_j; % the same for every ptype (HeteroAgentStationaryEqm_Case1_FHorz_PType checks this)

heteroagentparamsvecindex=[0; GEpriceindexes(:,2)];
[GEpricesvec,penalty]=ParameterConstraints_TransformParamsToOriginal(GEpricesvec,heteroagentparamsvecindex,GEPriceParamNames,heteroagentoptions);

% The number of elements of each ptype's block of each price (1, or N_j for a price that depends on age)
GEpricewidth_ii=zeros(nGEprices,1);
for pp=1:nGEprices
    GEpricewidth_ii(pp)=(GEpriceindexes(pp,2)-GEpriceindexes(pp,1)+1)/(1+(N_i-1)*GEprice_ptype(pp));
end

if heteroagentoptions.verbose==2
    fprintf(' \n')
    fprintf('Current GE prices: \n')
    for pp=1:nGEprices
        fprintf(['	%s:',repmat(' %8.4f',1,GEpriceindexes(pp,2)-GEpriceindexes(pp,1)+1),' \n'],GEPriceParamNames{pp},GEpricesvec(GEpriceindexes(pp,1):GEpriceindexes(pp,2)))
    end
end

%%
for pp=1:nGEprices % Not sure this is needed, have it just in case they are used when calling 'GeneralEqmConditionsFn', but I am pretty sure they never would be.
    Parameters.(GEPriceParamNames{pp})=reshape(GEpricesvec(GEpriceindexes(pp,1):GEpriceindexes(pp,2)),[],1);
end

AggVars_ConditionalOnPType=zeros(PTypeStructure.numFnsToEvaluate,N_i,'gpuArray'); % Create AggVars conditional on ptype.

for ii=1:N_i

    iistr=PTypeStructure.iistr{ii};
    for pp=1:length(GEPriceParamNames)
        if GEprice_ptype(pp)==0
            PTypeStructure.(iistr).Parameters.(GEPriceParamNames{pp})=reshape(GEpricesvec(GEpriceindexes(pp,1):GEpriceindexes(pp,2)),[],1); % scalar, or N_j-by-1
        else
            PTypeStructure.(iistr).Parameters.(GEPriceParamNames{pp})=reshape(GEpricesvec(GEpriceindexes(pp,1)+(ii-1)*GEpricewidth_ii(pp):GEpriceindexes(pp,1)+ii*GEpricewidth_ii(pp)-1),[],1); % this ptype's block, scalar or N_j-by-1
            % I also create an '_name' version that can be used for GE eqns that are cross-ptype
        end
    end

    % If z (or e) is determined in GE
    if heteroagentoptions.gridsinGE(ii)==1
        % Some of the shock grids depend on parameters that are determined in general eqm
        % The user's own grids are needed if jequaloneDist as a function is given them, or if CustomModelStats is
        KeepOriginalGrid=(PTypeStructure.(iistr).simoptions.jequaloneDist_usergrids==1 || (heteroagentoptions.useCustomModelStats==1 && heteroagentoptions.CustomModelStats_usergrids==1));
        [PTypeStructure.(iistr).z_gridvals_J, PTypeStructure.(iistr).pi_z_J, PTypeStructure.(iistr).vfoptions]=ExogShockSetup_FHorz(PTypeStructure.(iistr).n_z,PTypeStructure.(iistr).z_gridvals_J,PTypeStructure.(iistr).pi_z_J,PTypeStructure.(iistr).N_j,PTypeStructure.(iistr).Parameters,PTypeStructure.(iistr).vfoptions,3,KeepOriginalGrid);
        % Convert z and e to age-dependent joint-grids and transtion matrix
        % Note: Ignores which, just redoes both z and e
        if isfield(PTypeStructure.(iistr).simoptions,'z_grid')
            PTypeStructure.(iistr).simoptions.z_grid=PTypeStructure.(iistr).z_gridvals_J;
        end
        PTypeStructure.(iistr).simoptions.e_gridvals_J=PTypeStructure.(iistr).vfoptions.e_gridvals_J; % if no e, this is just empty anyway
        PTypeStructure.(iistr).simoptions.pi_e_J=PTypeStructure.(iistr).vfoptions.pi_e_J;
        if PTypeStructure.(iistr).simoptions.jequaloneDist_usergrids==1 && isfield(PTypeStructure.(iistr).vfoptions,'user_z_grid') % jequaloneDist as a function is given the user's own grids, and they must track the general eqm prices
            PTypeStructure.(iistr).simoptions.user_z_grid=PTypeStructure.(iistr).vfoptions.user_z_grid;
            PTypeStructure.(iistr).simoptions.user_pi_z=PTypeStructure.(iistr).vfoptions.user_pi_z;
        end
    end

    % If semiz is determined in GE
    if heteroagentoptions.gridsinGE_semiexo(ii)==1
        % Some of the shock grids depend on parameters that are determined in general eqm
        PTypeStructure.(iistr).vfoptions=SemiExogShockSetup_FHorz(PTypeStructure.(iistr).n_d,PTypeStructure.(iistr).N_j,PTypeStructure.(iistr).d_grid,PTypeStructure.(iistr).Parameters,PTypeStructure.(iistr).vfoptions,3);
        PTypeStructure.(iistr).simoptions.semiz_gridvals_J=PTypeStructure.(iistr).vfoptions.semiz_gridvals_J;
        PTypeStructure.(iistr).simoptions.pi_semiz_J=PTypeStructure.(iistr).vfoptions.pi_semiz_J;
    end


    [V_ii, Policy_ii]=ValueFnIter_Case1_FHorz(PTypeStructure.(iistr).n_d,PTypeStructure.(iistr).n_a,PTypeStructure.(iistr).n_z,PTypeStructure.(iistr).N_j,PTypeStructure.(iistr).d_grid, PTypeStructure.(iistr).a_grid, PTypeStructure.(iistr).z_gridvals_J, PTypeStructure.(iistr).pi_z_J, PTypeStructure.(iistr).ReturnFn, PTypeStructure.(iistr).Parameters, PTypeStructure.(iistr).DiscountFactorParamNames, PTypeStructure.(iistr).ReturnFnParamNames, PTypeStructure.(iistr).vfoptions);
    % Note: if the age weights are a general eqm price, StationaryDist reads this ptype's block of it from its Parameters
    StationaryDist_ii=StationaryDist_FHorz_Case1(PTypeStructure.(iistr).jequaloneDist,PTypeStructure.(iistr).AgeWeightParamNames,Policy_ii,PTypeStructure.(iistr).n_d,PTypeStructure.(iistr).n_a,PTypeStructure.(iistr).n_z,PTypeStructure.(iistr).N_j,PTypeStructure.(iistr).pi_z_J,PTypeStructure.(iistr).Parameters,PTypeStructure.(iistr).simoptions);
    % PTypeStructure.(iistr).simoptions.outputasstructure=0; % Want AggVars_ii as matrix to make it easier to add them across the PTypes (is set outside this script)
    if any(PTypeStructure.(iistr).FnsAndPTypeIndicator_ii) % a type none of the FnsToEvaluate are relevant to adds nothing to the aggregates (its column stays zero)
        AggVars_ii=EvalFnOnAgentDist_AggVars_FHorz_Case1(StationaryDist_ii, Policy_ii, PTypeStructure.(iistr).FnsToEvaluate, PTypeStructure.(iistr).Parameters, PTypeStructure.(iistr).FnsToEvaluateParamNames, PTypeStructure.(iistr).n_d, PTypeStructure.(iistr).n_a, PTypeStructure.(iistr).n_z, PTypeStructure.(iistr).N_j, PTypeStructure.(iistr).d_grid, PTypeStructure.(iistr).a_grid, PTypeStructure.(iistr).z_gridvals_J, PTypeStructure.(iistr).simoptions);

        AggVars_ConditionalOnPType(PTypeStructure.(iistr).FnsAndPTypeIndicator_ii,ii)=AggVars_ii;
    end

    if heteroagentoptions.useCustomModelStats==1
        V.(iistr)=V_ii;
        Policy.(iistr)=Policy_ii;
        StationaryDist.(iistr)=StationaryDist_ii;
    end
end
AggVars=sum(AggVars_ConditionalOnPType.*PTypeStructure.ptweights',2);
% Note: AggVars is a vector



%% Put GE parameters  and AggVars in structure, so they can be used for intermediateEqns and GeneralEqmEqns
% already did the basic GE params
for aa=1:length(AggVarNames)
    Parameters.(AggVarNames{aa})=AggVars(aa);
end

% Do the general eqm parameters that depend on ptype (each ptype's block, scalar or N_j-by-1)
for pp=1:length(GEPriceParamNames)
    if GEprice_ptype(pp)==1
        for ii=1:N_i
            Parameters.([GEPriceParamNames{pp},'_',PTypeStructure.Names_i{ii}])=reshape(GEpricesvec(GEpriceindexes(pp,1)+(ii-1)*GEpricewidth_ii(pp):GEpriceindexes(pp,1)+ii*GEpricewidth_ii(pp)-1),[],1);
        end
    end
end
% And do all the AggVars as well
for aa=1:length(AggVarNames)
    for ii=1:N_i
        Parameters.([AggVarNames{aa},'_',PTypeStructure.Names_i{ii}])=AggVars_ConditionalOnPType(aa,ii); % Note: this will create AggVar values of zero, even where they 'dont exist', but I don't think the user will get that wrong
    end
end


%% Custom Model Stats
if heteroagentoptions.useCustomModelStats==1
    StationaryDist.ptweights=PTypeStructure.ptweights;
    if heteroagentoptions.CustomModelStats_usergrids==0 || any(heteroagentoptions.gridsinGE)
        % Internal grids, as a struct with one field per ptype
        for ii=1:N_i
            iistr=PTypeStructure.iistr{ii};
            z_gridvals_J_PType.(iistr)=PTypeStructure.(iistr).z_gridvals_J;
            pi_z_J_PType.(iistr)=PTypeStructure.(iistr).pi_z_J;
        end
    end
    % A bunch of the inputs are stashed in heteroagentoptions.CustomModelStatsInputs
    % Note: CustomStats deliberately does not get AgeWeightParamNames and PTypeDistParamNames, user will anyway know them
    if heteroagentoptions.CustomModelStats_usergrids==0
        CustomStats=heteroagentoptions.CustomModelStats(V,Policy,StationaryDist,Parameters,heteroagentoptions.CustomModelStatsInputs.FnsToEvaluate,heteroagentoptions.CustomModelStatsInputs.n_d,heteroagentoptions.CustomModelStatsInputs.n_a,heteroagentoptions.CustomModelStatsInputs.n_z,heteroagentoptions.CustomModelStatsInputs.N_j,PTypeStructure.Names_i,heteroagentoptions.CustomModelStatsInputs.d_grid,heteroagentoptions.CustomModelStatsInputs.a_grid,z_gridvals_J_PType,pi_z_J_PType,heteroagentoptions,heteroagentoptions.CustomModelStatsInputs.vfoptions,heteroagentoptions.CustomModelStatsInputs.simoptions);
    elseif heteroagentoptions.CustomModelStats_usergrids==1
        if any(heteroagentoptions.gridsinGE) % grids depend on GE prices (for at least one ptype), so give the user's own grids as rebuilt from the current prices
            for ii=1:N_i
                iistr=PTypeStructure.iistr{ii};
                user_z_grid_PType.(iistr)=PTypeStructure.(iistr).vfoptions.user_z_grid;
                user_pi_z_PType.(iistr)=PTypeStructure.(iistr).vfoptions.user_pi_z;
            end
            heteroagentoptions.CustomModelStatsInputs.z_grid=user_z_grid_PType;
            heteroagentoptions.CustomModelStatsInputs.pi_z=user_pi_z_PType;
        end
        CustomStats=heteroagentoptions.CustomModelStats(V,Policy,StationaryDist,Parameters,heteroagentoptions.CustomModelStatsInputs.FnsToEvaluate,heteroagentoptions.CustomModelStatsInputs.n_d,heteroagentoptions.CustomModelStatsInputs.n_a,heteroagentoptions.CustomModelStatsInputs.n_z,heteroagentoptions.CustomModelStatsInputs.N_j,PTypeStructure.Names_i,heteroagentoptions.CustomModelStatsInputs.d_grid,heteroagentoptions.CustomModelStatsInputs.a_grid,heteroagentoptions.CustomModelStatsInputs.z_grid,heteroagentoptions.CustomModelStatsInputs.pi_z,heteroagentoptions,heteroagentoptions.CustomModelStatsInputs.vfoptions,heteroagentoptions.CustomModelStatsInputs.simoptions);
    end
    % Note: anything else you want, just 'hide' it in heteroagentoptions
    customstatnames=fieldnames(CustomStats);
    for pp=1:length(customstatnames)
        Parameters.(customstatnames{pp})=CustomStats.(customstatnames{pp});
    end
end


%% Intermediate Eqns
if isfield(heteroagentoptions,'intermediateEqns')
    % Note: intermediateEqns just take in things from the Parameters structure, as do GeneralEqmEqns (AggVars get put into structure), hence just use the GeneralEqmConditions_Case1_v3g().

    intEqnnames=fieldnames(heteroagentoptions.intermediateEqns);
    intermediateEqnsVec=zeros(1,sum(heteroagentoptions.intermediateEqnsptype==0)+N_i*sum(heteroagentoptions.intermediateEqnsptype==1));

    % Do the intermediateEqns, in order
    gg_c=0;
    for gg=1:length(intEqnnames)
        if heteroagentoptions.intermediateEqnsptype(gg)==0 % standard intermediateEqn
            gg_c=gg_c+1;
            intermediateEqnsVec(gg_c)=GeneralEqmConditions_Case1_v3g(heteroagentoptions.intermediateEqnsCell{gg}, heteroagentoptions.intermediateEqnParamNames(gg_c).Names, Parameters);
            Parameters.(intEqnnames{gg})=intermediateEqnsVec(gg_c);

            % if the intermediateEqn is using '_name', then put it into Params as a structure with name
            intEqnnames_gg=intEqnnames{gg};
            if contains(intEqnnames_gg,'_') % potential uses '_name'
                for ii=1:N_i
                    lname=length(PTypeStructure.Names_i{ii});
                    if length(intEqnnames_gg)>lname+1 % only check if intEqnnames_gg is long enough to be possible
                        if strcmp(intEqnnames_gg(end-lname:end),['_',PTypeStructure.Names_i{ii}])
                            Parameters.(intEqnnames_gg(1:end-lname-1)).(PTypeStructure.Names_i{ii})=Parameters.(intEqnnames{gg});
                            % E.g., creates Parameters.r.ptype001 from Parameters.r_ptype001
                        end
                    end
                end
            end
        elseif heteroagentoptions.intermediateEqnsptype(gg)==1 % Do this intermediateEqn condition conditional on ptype
            for ii=1:N_i % This General eqm condition has to hold conditional on each ptype
                gg_c=gg_c+1;
                intermediateEqnsVec(gg_c)=GeneralEqmConditions_Case1_v3g_ptype(heteroagentoptions.intermediateEqnsCell{gg}, heteroagentoptions.intermediateEqnParamNames(gg_c).Names, Parameters);
                Parameters.(intEqnnames{gg}).(PTypeStructure.Names_i{ii})=intermediateEqnsVec(gg_c);
                % also, just in case they need to be used again, add the _name version
                Parameters.([intEqnnames{gg},'_',PTypeStructure.Names_i{ii}])=intermediateEqnsVec(gg_c);
            end
        end
    end
end


%% Evaluate the General Eqm Eqns
% Each eqn is (GEptype?N_i:1)*(GE_by_age?N_j:1) conditions, in eqn order, ptype as the outer index.
% GeneralEqmEqnParamNames has one entry per eqn, and per ptype for an eqn in GEptype (with the '_name' inputs), so it
% has its own counter, gg_n.
GEeqnnames=fieldnames(GeneralEqmEqns);
GEcondnindexes=zeros(length(GEeqnnames),2); % [start,end] of the conditions of each eqn
gg_c=0;
for gg=1:length(GEeqnnames)
    GEcondnindexes(gg,1)=gg_c+1;
    gg_c=gg_c+(1+(N_i-1)*heteroagentoptions.GEptype(gg))*(1+(N_j-1)*heteroagentoptions.GE_by_age(gg));
    GEcondnindexes(gg,2)=gg_c;
end
GeneralEqmConditionsVec=zeros(1,gg_c);
gg_c=0;
gg_n=0;
for gg=1:length(GEeqnnames)
    for ii=1:(1+(N_i-1)*heteroagentoptions.GEptype(gg)) % once, or once per ptype if the eqn depends on ptype
        gg_n=gg_n+1;
        if heteroagentoptions.GE_by_age(gg)==0
            gg_c=gg_c+1;
            if heteroagentoptions.GEptype(gg)==0 % Standard general eqm condition
                GeneralEqmConditionsVec(gg_c)=GeneralEqmConditions_Case1_v3g(GeneralEqmEqnsCell{gg}, GeneralEqmEqnParamNames(gg_n).Names, Parameters);
            else % Conditional on ptype (uses the '_name' inputs)
                GeneralEqmConditionsVec(gg_c)=GeneralEqmConditions_Case1_v3g_ptype(GeneralEqmEqnsCell{gg}, GeneralEqmEqnParamNames(gg_n).Names, Parameters);
            end
        else
            % Depends on age: every input is passed whole, as a row, and the eqn returns N_j conditions
            GEageParamsCell=cell(length(GeneralEqmEqnParamNames(gg_n).Names),1);
            for pp=1:length(GeneralEqmEqnParamNames(gg_n).Names)
                GEageParamsCell{pp}=reshape(Parameters.(GeneralEqmEqnParamNames(gg_n).Names{pp}),1,[]);
            end
            GeneralEqmConditionsVec(gg_c+1:gg_c+N_j)=reshape(GeneralEqmEqnsCell{gg}(GEageParamsCell{:}),1,N_j);
            gg_c=gg_c+N_j;
        end
    end
end


%% We might want to output GE conditions as a vector or structure
if heteroagentoptions.outputGEform==0 % scalar
    if heteroagentoptions.multiGEcriterion==0
        GeneralEqmConditions=sum(abs(heteroagentoptions.multiGEweights.*GeneralEqmConditionsVec));
    elseif heteroagentoptions.multiGEcriterion==1 %the measure of market clearance is to take the sum of squares of clearance in each market
        GeneralEqmConditions=sqrt(sum(heteroagentoptions.multiGEweights.*(GeneralEqmConditionsVec.^2)));
    end
    if penalty>0 % a constrained price was clipped at the cutoffs of its transform, so the model was not given the price the optimizer chose; inflate the criterion to push it back
        GeneralEqmConditions=1.2*penalty*GeneralEqmConditions; % 20% markup, plus the size of the violation
    end
    if heteroagentoptions.outputgather==1
        GeneralEqmConditions=gather(GeneralEqmConditions);
    end
elseif heteroagentoptions.outputGEform==1 % vector
    GeneralEqmConditions=GeneralEqmConditionsVec;
    if heteroagentoptions.outputgather==1
        GeneralEqmConditions=gather(GeneralEqmConditions);
    end
elseif heteroagentoptions.outputGEform==3 % vector of lsqnonlin() residuals: weighted by sqrt(multiGEweights), so the sum of squares is the multiGEcriterion=1 criterion squared; sqrt(penalty) appended so a clipped constrained price adds penalty to the sum of squares (0 inside the cutoffs, which keeps the residual length constant)
    GeneralEqmConditions=[sqrt(heteroagentoptions.multiGEweights).*GeneralEqmConditionsVec, sqrt(penalty)];
    if heteroagentoptions.outputgather==1
        GeneralEqmConditions=gather(GeneralEqmConditions);
    end
elseif heteroagentoptions.outputGEform==2 % structure
    clear GeneralEqmConditions
    for gg=1:length(GEeqnnames)
        % 1-by-N_i for an eqn that depends on ptype, 1-by-N_j for one that depends on age, 1-by-(N_i*N_j) if both (ptype the outer index)
        GeneralEqmConditions.(GEeqnnames{gg})=GeneralEqmConditionsVec(GEcondnindexes(gg,1):GEcondnindexes(gg,2));
    end
end



%% Give feedback on current iteration
if heteroagentoptions.verbose==1 % When=2, we report these earlier
    fprintf(' \n')
    fprintf('Current GE prices: \n')
    for pp=1:nGEprices
        fprintf(['	%s:',repmat(' %8.4f',1,GEpriceindexes(pp,2)-GEpriceindexes(pp,1)+1),' \n'],GEPriceParamNames{pp},GEpricesvec(GEpriceindexes(pp,1):GEpriceindexes(pp,2)))
    end
end
if heteroagentoptions.verbose>=1
    fprintf('Current aggregate variables: \n')
    for aa=1:length(AggVarNames)
        fprintf(heteroagentoptions.verboseaccuracy1,AggVarNames{aa},AggVars(aa)); % Note, this is done differently here because AggVars itself has been set as a matrix
    end
    fprintf('Current aggregate variables, conditional on ptype: \n')
    for aa=1:length(AggVarNames)
        fprintf(heteroagentoptions.verboseaccuracy1ptype,AggVarNames{aa},AggVars_ConditionalOnPType(aa,:)); % Note, this is done differently here because AggVars itself has been set as a matrix
    end
    fprintf('Current GeneralEqmEqns: \n')
    for gg=1:length(GEeqnnames)
        fprintf(['	%s:',repmat(' %8.6f',1,GEcondnindexes(gg,2)-GEcondnindexes(gg,1)+1),' \n'],GEeqnnames{gg},GeneralEqmConditionsVec(GEcondnindexes(gg,1):GEcondnindexes(gg,2)))
    end
end



% If recording the price history, do that
if heteroagentoptions.pricehistory==1
    load pricehistory.mat GEpricepath GEcondnpath itercount
    itercount=itercount+1;
    GEpricepath(:,itercount)=GEpricesvec;
    GEcondnpath(:,itercount)=GeneralEqmConditionsVec;
    save pricehistory.mat GEpricepath GEcondnpath itercount
end




end
