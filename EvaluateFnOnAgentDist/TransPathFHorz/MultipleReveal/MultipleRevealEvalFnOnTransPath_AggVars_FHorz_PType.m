function [RealizedAggVarsPath, AggVarsPath]=MultipleRevealEvalFnOnTransPath_AggVars_FHorz_PType(FnsToEvaluate, AgentDistPath, PolicyPath, PricePath, ParamPath, Parameters, T, n_d, n_a, n_z, N_j, Names_i, d_grid, a_grid,z_grid, transpathoptions, simoptions)

revealperiodnames=fieldnames(ParamPath);
nReveals=length(revealperiodnames);
% Just assume that the reveals are all set up correctly, as they already solved PricePath
revealperiods=zeros(nReveals,1);
for rr=1:nReveals
    currentrevealname=revealperiodnames{rr};
    try
        revealperiods(rr)=str2double(currentrevealname(2:end));
    catch
        error('Multiple reveal transition paths: a field in ParamPath is misnamed (it must be tXXXX, where the X are numbers; you have one of the XXXX not being a number)')
    end
end
historylength=revealperiods(nReveals)+T-1; % length of realized path

% Setup N_i and Names_i
if iscell(Names_i)
    N_i=length(Names_i);
else
    N_i=Names_i;
    Names_i={'ptype001'};
    for ii=2:N_i
        if ii<10
            Names_i{ii}=['ptype00',num2str(ii)];
        elseif ii<100
            Names_i{ii}=['ptype0',num2str(ii)];
        elseif ii<1000
            Names_i{ii}=['ptype',num2str(ii)];
        end
    end
end

AggVarNames=fieldnames(FnsToEvaluate);
for rr=1:nReveals
    PricePath_rr=PricePath.(revealperiodnames{rr});
    ParamPath_rr=ParamPath.(revealperiodnames{rr});
    AgentDistPath_rr=AgentDistPath.(revealperiodnames{rr});
    PolicyPath_rr=PolicyPath.(revealperiodnames{rr});

    if rr<nReveals
        durationofreveal_rr=revealperiods(rr+1)-revealperiods(rr);
    else
        durationofreveal_rr=T;
    end

    AggVarsPath_rr=EvalFnOnTransPath_AggVars_Case1_FHorz_PType(FnsToEvaluate, AgentDistPath_rr, PolicyPath_rr, PricePath_rr, ParamPath_rr, Parameters, T, n_d, n_a, n_z, N_j, Names_i, d_grid, a_grid,z_grid, transpathoptions, simoptions);
    AggVarsPath.(revealperiodnames{rr})=AggVarsPath_rr;

    for ii=1:N_i
        if rr==1
            for aa=1:length(AggVarNames)
                RealizedAggVarsPath.(AggVarNames{aa}).Mean=zeros(1,historylength);
            end
        end

        for aa=1:length(AggVarNames)
            temp=RealizedAggVarsPath.(AggVarNames{aa}).Mean;
            temp2=AggVarsPath_rr.(AggVarNames{aa}).Mean;
            if rr<nReveals
                temp(revealperiods(rr):revealperiods(rr+1)-1)=temp2(1:durationofreveal_rr);
            else
                temp(revealperiods(rr):end)=temp2(1:durationofreveal_rr);
            end
            RealizedAggVarsPath.(AggVarNames{aa}).Mean=temp;
        end
    end

    %% Update transpathoptions.initialvalues (for _tminus1) for use in the next reveal (as in MultipleRevealTransitionPath_FHorz_PType)
    % The next reveal starts in period durationofreveal_rr+1 of the current path, so its period 0 is period durationofreveal_rr
    % An initial value that depends on ptype (a structure with a field per ptype) is carried over for each ptype
    if rr<nReveals && isfield(transpathoptions,'initialvalues')
        InitialValuesNames=fieldnames(transpathoptions.initialvalues);
        for vv=1:length(InitialValuesNames)
            if isfield(PricePath_rr,InitialValuesNames{vv})
                temp_vv=PricePath_rr.(InitialValuesNames{vv}); % something-by-T, or a structure of these by ptype
                if isstruct(temp_vv)
                    transpathoptions.initialvalues.(InitialValuesNames{vv})=struct(); % (it may have been a vector of length N_i, the structure form works for every shape)
                    for ii=1:N_i
                        if isfield(temp_vv,Names_i{ii})
                            temp_ii=temp_vv.(Names_i{ii});
                            transpathoptions.initialvalues.(InitialValuesNames{vv}).(Names_i{ii})=temp_ii(:,durationofreveal_rr);
                        end
                    end
                else
                    transpathoptions.initialvalues.(InitialValuesNames{vv})=temp_vv(:,durationofreveal_rr);
                end
            elseif isfield(ParamPath_rr,InitialValuesNames{vv})
                temp_vv=ParamPath_rr.(InitialValuesNames{vv}); % something-by-T, or a structure of these by ptype
                initialvalue_prev=transpathoptions.initialvalues.(InitialValuesNames{vv});
                if isstruct(temp_vv)
                    transpathoptions.initialvalues.(InitialValuesNames{vv})=struct(); % (it may have been a vector of length N_i, the structure form works for every shape)
                    for ii=1:N_i
                        if isfield(temp_vv,Names_i{ii})
                            temp_ii=temp_vv.(Names_i{ii});
                            if size(temp_ii,2)~=T
                                temp_ii=temp_ii'; % make it something-by-T
                            end
                            transpathoptions.initialvalues.(InitialValuesNames{vv}).(Names_i{ii})=temp_ii(:,durationofreveal_rr);
                        else % this parameter is not on the path for this ptype, so it keeps its initial value
                            if isstruct(initialvalue_prev)
                                transpathoptions.initialvalues.(InitialValuesNames{vv}).(Names_i{ii})=initialvalue_prev.(Names_i{ii});
                            elseif numel(initialvalue_prev)==N_i && N_i>1
                                transpathoptions.initialvalues.(InitialValuesNames{vv}).(Names_i{ii})=initialvalue_prev(ii);
                            else
                                transpathoptions.initialvalues.(InitialValuesNames{vv}).(Names_i{ii})=initialvalue_prev;
                            end
                        end
                    end
                else
                    if size(temp_vv,2)~=T
                        temp_vv=temp_vv'; % make it something-by-T
                    end
                    transpathoptions.initialvalues.(InitialValuesNames{vv})=temp_vv(:,durationofreveal_rr);
                end
            elseif isfield(AggVarsPath_rr,InitialValuesNames{vv})
                if isstruct(transpathoptions.initialvalues.(InitialValuesNames{vv})) % the aggregate variable conditional on ptype
                    for ii=1:N_i
                        temp_ii=AggVarsPath_rr.(InitialValuesNames{vv}).(Names_i{ii}).Mean; % 1-by-T
                        transpathoptions.initialvalues.(InitialValuesNames{vv}).(Names_i{ii})=temp_ii(durationofreveal_rr);
                    end
                else % pooled across ptypes
                    temp_vv=AggVarsPath_rr.(InitialValuesNames{vv}).Mean; % 1-by-T
                    transpathoptions.initialvalues.(InitialValuesNames{vv})=temp_vv(durationofreveal_rr);
                end
            end
        end
    end
end


end