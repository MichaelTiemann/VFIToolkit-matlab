function output1 = ImportPSIDdata(jobname,options)
% Import the PSID data (and some of metadata) into matlab
%
% So, for example, I downloaded some PSID data and the data was called
% J226269.txt. To import it to matlab I then run
%    options.datatype='rawdata';
%    PSIDexplore=ImportPSIDdata('J226269',options)
%
% options.datatype is REQUIRED, and must be exactly one of:
%   'rawdata':   the PSID data as downloaded.
%   'randomize': a randomized copy that keeps the 'shape' of the data, but in which no
%                individual-level record is real. Intended for building and debugging
%                data-analysis code without seeing the PSID data (e.g. when working
%                with an AI/LLM, which the PSID Conditions of Use prohibit from using
%                PSID data). Once the code runs, do a single run with 'rawdata' that
%                outputs only aggregate results.
% There is no default; ImportPSIDdata errors if options.datatype is not set.
%
% What 'randomize' does (variable types are from the codebook, see below):
%   'id' variables (interview/family/ID numbers, person numbers, sequence numbers, relation to
%      head/reference person, release numbers) are kept as they are, so the panel structure (who is in
%      which family, which person-years exist) is the real one.
%   Every other variable is shuffled across persons, separately for each variable (so
%      cross-variable correlations and within-person persistence are destroyed). The shuffle
%      moves valid values and special codes (value-labelled codes, e.g. 0=Inap., 98/99=DK/NA,
%      top-codes) alike, so no answer stays on its real person (many Inap. codes come from skip
%      patterns, e.g. 'Inap.: not working for money now', so they are answers too). Blank cells stay.
%      The shuffle is within groups of persons defined by the id variables of the variable's year:
%      in a family unit that year or not (sequence number 1-20), and head / wife / other / not in
%      the data (relation to head). Without those, by whether that year's interview number is
%      valid; without that either, over all persons. So, e.g., a head present that year gets the
%      income (or Inap./DK code) of another head present that year, and sample sizes after
%      selecting present heads are realistic. The groups are in output1.randomizegroups.
%      Small groups: within a group the counts of each value are kept, so a person alone in a
%      group would keep their real value. So, for each variable, groups with fewer than
%      options.mingroupsize non-blank cells are pooled; if the pool is still smaller than
%      that, it is merged into the largest group (with a warning saying how many). Which groups
%      were merged is in output1.randomizemerges.
%   'continuous' variables are additionally jittered (valid values only; special codes are
%      moved by the shuffle but never changed): each value is replaced by a
%      uniform draw between two adjacent order statistics, at a rank drawn at random
%      within options.noisewindow*N ranks of its own, so exact real values (e.g. rare
%      top incomes) do not appear. The jittered values keep the shape of the real
%      distribution, including the tails, and stay within the real min and max.
%   Extra 'injected' persons are appended so that every value-labelled code of every
%      variable appears at least once (including codes that do not occur in the real
%      data). They copy the id variables of a random real person, but get a new (unique)
%      person number. They are flagged by output1.isInjected.
%   Results of 'randomize' are meaningless numbers; they only show that the code runs.
%   Every call randomizes afresh (the random number generator gets its whole state from
%   a secure random source, java.security.SecureRandom), and there is deliberately no
%   seed option: anyone who knows the seed could undo the permutations. So 'randomize'
%   gives different data every time; save the output if you want to reuse it.
%
% Optional:
%   options.noisewindow=0.05: jitter window as a fraction of the number of valid
%                            observations of each variable (0 means just permute).
%   options.idvariables={}:  names of further variables to treat as 'id' (kept fixed).
%   options.mingroupsize=10: smallest number of non-blank cells a variable's group may have
%                            before it is merged (see above).
%
% Output fields besides the variables themselves:
%   output1.datatype:   'rawdata' or 'randomize' (put this in the filenames of anything
%                       produced from the data, so randomized results cannot be
%                       mistaken for real ones)
%   output1.isInjected: 1-by-N logical, true for the injected persons ('rawdata': all false)
%   output1.randomizegroups ('randomize' only): for each year (field 'y1990' etc.), group
%                       (1-by-N, real persons) and basedon (the id variables that define it)
%   output1.randomizemerges ('randomize' only): for each variable with merged groups, a
%                       matrix with rows [group, group it was shuffled with]
%   output1.(name).codebook: label, year, type ('id'|'categorical'|'continuous'), width,
%                       codes (value-labelled values and labels), ranges (labelled
%                       value ranges), specialcodes (values 'randomize' never jitters)
%   The codebook is public PSID documentation (built from the .xml codebook: labels and the
%   value labels in LIST_CODE), it contains no respondent data.
%
% To use this you must download your PSID data with 'xml' cookbook
% and with the data for SPSS.
% You must rename the two files ending in '.sps' to instead end in '_sps.txt'.
%
%
% For the inputted 'jobname' --- the filename/code of your PSID dataset this
% code reads the metadata from the '.xml' file, finds out the fixed widths for
% each variable from the '.sps' file, and then imports the data itself from
% the '.txt' file.
%
% Output:
%  PSIDexplore: a structure that contains all the data and metadata

output1=struct();

%% options.datatype must be set, to exactly 'randomize' or 'rawdata' (no default, no partial matches)
if nargin<2 || ~isstruct(options) || ~isfield(options,'datatype') || ~(ischar(options.datatype) || (isstring(options.datatype) && isscalar(options.datatype))) || ~any(strcmp(options.datatype,{'randomize','rawdata'}))
    error("ImportPSIDdata: you must set options.datatype to either 'randomize' or 'rawdata' (there is no default)")
end
options.datatype=char(options.datatype);
if isfield(options,'seed')
    error('ImportPSIDdata: there is no options.seed; randomize uses a fresh secure random state every call (a known seed would let anyone undo the randomization)')
end
if ~isfield(options,'noisewindow')
    options.noisewindow=0.05;
end
if ~isfield(options,'idvariables')
    options.idvariables={};
end
if ~isfield(options,'mingroupsize')
    options.mingroupsize=10;
end
if ~isscalar(options.mingroupsize) || options.mingroupsize<1 || options.mingroupsize~=round(options.mingroupsize)
    error('ImportPSIDdata: options.mingroupsize must be a positive integer')
end
if options.noisewindow<0 || options.noisewindow>=1
    error('ImportPSIDdata: options.noisewindow must be in [0,1)')
end

%%
disp(['Starting import of PSID data for jobname ', jobname, ' (options.datatype=''',options.datatype,''')'])

% jobname='J226274'

filename_xml = [jobname,'_codebook.xml']; % the .xml cookbook containing the metadata
filename_txt = [jobname,'.txt']; % the .txt file containing the data itself
filename_sps = [jobname,'_sps.txt']; % contains the formatting info needed to get the data from the .txt file
                                     % Note: you need to rename the .sps as _sps.txt (code checks for this and asks you to if you haven't)
filename_listcodes = [jobname, '_formats_sps.txt'];

%% Read the .xml file to find out all of the details of the variables
disp(['Import of PSID data for jobname ', jobname, ' currently at step 1 of 4'])
PSIDdata=struct;
PSIDsummary=struct;
xDoc=xmlread(filename_xml);
allvariables=xDoc.getElementsByTagName('VARIABLE');
nPSIDvariables=allvariables.getLength;

strnamevec={'name','year','type_id','label','qtext','etext'}; %,'list_code'}; %It is important that 'name' is the first of these to be retrieved
tagnamevec={'NAME','YEAR','TYPE_ID','LABEL','QTEXT','ETEXT'}; %,'LIST_CODE'};

for ii=1:nPSIDvariables
    thisvariable = allvariables.item(ii-1); % xml are indexed from 0

    for jj=1:length(strnamevec)
        strname=strnamevec{jj};
        tagname=tagnamevec{jj};

        thisfield = thisvariable.getElementsByTagName(tagname);
        field = thisfield.item(0);
        temp =cellstr(char(field.getFirstChild.getData));
        PSIDsummary.(strname){ii}=temp;
        name=PSIDsummary.name{ii};
        PSIDdata.(name{:}).(strname)=temp;
    end
    % The value labels: each CODE in LIST_CODE has a VALUE (a value, e.g. '0' or '9,999,999', or a range, e.g.
    % '1 - 9,999,998') and a TEXT (its label). Used for the codebook. [The _formats.sps (list_code below) has no
    % value labels for amounts such as incomes, and spells out ranges value by value, so the codebook uses these.]
    thiscodes=thisvariable.getElementsByTagName('CODE');
    xmlcodes=cell(thiscodes.getLength,2);
    for cc=1:thiscodes.getLength
        xmlcodes{cc,1}=strtrim(char(thiscodes.item(cc-1).getElementsByTagName('VALUE').item(0).getTextContent));
        xmlcodes{cc,2}=strtrim(char(thiscodes.item(cc-1).getElementsByTagName('TEXT').item(0).getTextContent));
    end
    PSIDdata.(name{:}).xmlcodes=xmlcodes;
end

% list_codes are stored in the .xml, but I can't seem to get them out of
% this. So I get them from '_format.sps' instead (which has to be renamed
% '_format_sps.txt' to enable Matlab to access it).
if exist([jobname,'_formats_sps.txt'],'file')~=2
    error(['Matlab cannot access the data inside ',jobname,'_formats.sps directly. Please rename this file to ',jobname,'formats_sps.txt (or create a duplicate copy renamed in this manner)'])
end
fid = fopen(filename_listcodes,'r');
tline = fgetl(fid);
ii=1;
while ii<=nPSIDvariables
    name=PSIDsummary.name{ii};
    % Go through each line until you find the variable name
    if ~isempty(strfind(tline,PSIDsummary.name{ii}))
        jj=1;
        while jj<Inf
            tline = fgetl(fid);
            if strcmp(strtrim(tline),'.')
                jj=Inf;
            else
                PSIDdata.(name{:}).list_code(jj,1)={tline};
                jj=jj+1;
        	end
        end
        ii=ii+1;
        frewind(fid); % PSID xml file contains the variables 'out of order', so have to reset to beginning each time.
    else
        tline = fgetl(fid);
    end

    if ~ischar(tline) % Has reached end of the file without finding list_code for that variable, so set to empty and just move on to next variable
        ii=ii+1;
        frewind(fid); % PSID xml file contains the variables 'out of order', so have to reset to beginning each time.
        tline = fgetl(fid);
    end
end
fclose(fid);

%% Now, read the .sps file to find out all of the variable locations.
disp(['Import of PSID data for jobname ', jobname, ' currently at step 2 of 4'])
% To do this you must rename the .sps as _sps.txt as otherwise matlab cannot read it.
% Following two lines do this for you by creating a copy of the .sps and
% then renaming it.

if exist([jobname,'_sps.txt'],'file')~=2
    error(['Matlab cannot access the data inside ',jobname,'.sps directly. Please rename this file to ',jobname,'_sps.txt (or create a duplicate copy renamed in this manner)'])
end


% April 2017: PSID sps file layout has changed. Old version is commented out below the following new version.
% April 2018: some PSID variable names now have an A2 or A3 on the end. Have had to make some minor changes to allow for this.
% June 2018: Correction: realised large data sets were used they were creating an error when the fixed locations reached four-digits:
%                   Just had to make it 'temp+7+25' instead of 20 when creating 'tempstr'.
PSIDfixedlengths=zeros(nPSIDvariables,1);
fid = fopen(filename_sps,'r');
tline = fgetl(fid);
ii=1;
while ii<=nPSIDvariables
    if ~isempty(strfind(tline,PSIDsummary.name{ii}))
        temp=strfind(tline,PSIDsummary.name{ii}); % Find the name of the variable
        % Filter substring hits down to whole-token matches so that a
        % short name (S117) doesn't false-positive inside a longer one
        % (S117A) on the same line -- .sps packs many decls per line.
        % PSIDsummary.name{ii} is stored as a 1x1 cell (see line 56's
        % `name{:}` idiom), so unwrap with char() to get the true string length.
        nameLen = length(char(PSIDsummary.name{ii}));
        prevOk  = (temp == 1)                       | ~isstrprop(tline(max(temp-1,1)),                  'alphanum');
        afterOk = (temp+nameLen-1 == length(tline)) | ~isstrprop(tline(min(temp+nameLen, length(tline))), 'alphanum');
        temp    = temp(prevOk & afterOk);
        if isempty(temp), tline = fgetl(fid); continue, end   % no real match on this line
        tempstr=tline(temp+7:min(temp+7+25,length(tline)));  % Grab a bunch of the characters that come after the variable name
        temp2=strfind(tempstr,'-'); % Find the '-' in the middle of tempstr
        % Figure out the length of this variable (in number of characters)
        % [This is a bit of a silly way to do it but is how the old PSID
        % sps formatting files gave the info and saves me rewriting Step 3
        % of 4 in this command.]
        firstpart=strtrim(tempstr(1:temp2-1)); % Start of April 2018 modification: grab this, then if it contains any spaces remove everything prior to first space. This gets rid of 'A2' etc at end of variable names.
        if max(isspace(firstpart))==1
            % Remove characters one by one until get to a space
            firstspace=0;
            while firstspace==0
                if ~isspace(firstpart(1))
                    firstpart=firstpart(2:end);
                else
                    firstspace=1;
                end
            end
        end % End of April 2018 modification.
        PSIDfixedlengths(ii)=1+str2num(strtrim(tempstr(temp2+1:end)))-str2num(strtrim(firstpart)); %str2num(strtrim(tempstr(1:temp2-1)));
        ii=ii+1;
        frewind(fid); % PSID xml file contains the variables 'out of order', so have to reset to beginning each time.
    else
        tline = fgetl(fid);
    end

    if ~ischar(tline)
        break
    end
end
fclose(fid);
% % PSIDfixedlengths=zeros(nPSIDvariables,2);
% % fid = fopen(filename_sps,'r');
% % tline = fgetl(fid);
% % % First, go find the 'FORMATS' information. This is the only info we will need.
% % foundFORMATS=0;
% % while foundFORMATS==0
% %     if length(tline)>6
% % %         if strcmp('FORMATS',tline(1:7))==1
% %         if strcmp('DATA LIST',tline(1:9))==1
% %             foundFORMATS=1;
% %         end
% %     end
% %     tline = fgetl(fid);
% %     if tline==-1
% %         break
% %     end
% % end
% % ii=0;
% % % Now, just keep getting the formatting info until hit '.'
% % while ~strcmp('.',strtrim(tline))
% %     for tlinescan=1:length(tline)-1
% %         if strcmp(tline(tlinescan:tlinescan+1),'(F')
% %             ii=ii+1;
% %             PSIDfixedlengths(ii,1)=str2num(tline(tlinescan+2));
% %             PSIDfixedlengths(ii,2)=str2num(tline(tlinescan+4));
% %         end
% %     end
% %     tline = fgetl(fid);
% %     if tline==-1
% %         break
% %     end
% % end
if ii~=nPSIDvariables+1
    if ii<=nPSIDvariables
        stalledOn = char(PSIDsummary.name{ii});
    else
        stalledOn = '(past end)';
    end
    fprintf(['ImportPSIDdata warning: step 2 processed %d of %d variables. ', ...
             'First unprocessed variable: %s\n'], ...
             ii-1, nPSIDvariables, stalledOn);
end

%% Now we do the actual importing of the data
disp(['Import of PSID data for jobname ', jobname, ' currently at step 3 of 4'])

% Memory: the whole file is read into one char matrix (one row per person, 2 bytes per character), and each variable's
% 'value' is cut from its columns. (Previously each line was split into a variables-by-persons cell of strings, which was
% then copied into PSIDexplore, and a numeric copy of everything was built and never used; for large extracts those
% copies cost tens of GB.) The strings in 'value' are the same as before: the characters of each fixed-width field.
PSIDcumfixedlengths=cumsum(PSIDfixedlengths(:,1));
PSIDstartcols=[1;PSIDcumfixedlengths(1:end-1)+1];
PSIDtext=splitlines(fileread(filename_txt));
if isempty(PSIDtext{end}) % the newline at the end of the file
    PSIDtext(end)=[];
end
nPSIDhouseholds=numel(PSIDtext);
PSIDtext=char(PSIDtext);

%% Create structure that contain everything: metadata and the data itself
disp(['Import of PSID data for jobname ', jobname, ' currently at step 4 of 4'])

PSIDexplore = struct;
% Following loops are poorly constructed, but does the job. Could be sped up.
for ii=1:nPSIDvariables
    name=PSIDsummary.name{ii};
    PSIDexplore.(name{:}).value=num2cell(PSIDtext(:,PSIDstartcols(ii):PSIDcumfixedlengths(ii)),2)'; % 1-by-nPSIDhouseholds cell of strings
    %PSIDexplore.var(ii).name=name;
    for kk=2:length(strnamevec)
        strname=strnamevec{kk};
        temp=PSIDsummary.(strname){ii};
        PSIDexplore.(name{:}).(strname)=temp;
    end
end
% Given that PSIDexplore is largely just a combination of PSIDsummary of PSIDdata I should really
% take advantage of this to speed up these loops.
clear PSIDtext

%% Currently 'value' contains the data. But it is all cells of strings while much of the actual data is numerical.
% I therefore have decided to also create 'value2' which converts it all
% into numerical data (and puts NaN where there are missing numbers), as
% well as converting to matrix (instead of cell)

disp('The field called value is the actual data, where there is a value2 it is an attempt to automatically convert to a numerical array (it is advised to compare value and value2 before using value2)')
for ii=1:nPSIDvariables
    name=PSIDsummary.name{ii};
    if isfield(PSIDexplore.(name{:}),'value')
        % First, check out the first 3 entries, to guess if this is actually numerical data
        seems_like_a_number=1;
        try % try the first
            str2double(PSIDexplore.(name{:}).value(1));
        catch
            seems_like_a_number=0; % if failed, probably not a number
        end
        try % try the second
            str2double(PSIDexplore.(name{:}).value(2));
        catch
            seems_like_a_number=0; % if failed, probably not a number
        end
        try % try the third
            str2double(PSIDexplore.(name{:}).value(3));
        catch
            seems_like_a_number=0; % if failed, probably not a number
        end

        if seems_like_a_number==1 % If it seems that it is numerical data
            % Currently MyPSIDdataset.V3.value are strings, so we need to convert them to numbers
            temp=cellfun(@str2num,PSIDexplore.(name{:}).value,'un',0); % not sure what ,'un',0) does here, copy-pasted it from internet
            % Before converting to a matrix, we have to replace the empty cells with nan
            empties = cellfun('isempty',temp);
            % Now change all the empty cells in temp from empty strings '' to double NaN
            temp(empties) = {NaN};
            PSIDexplore.(name{:}).value2=cell2mat(temp);
        end
    end
end

%% Codebook (public PSID documentation: built from the .xml label, year and value labels (LIST_CODE), and the .sps widths)
disp(['Import of PSID data for jobname ', jobname, ' building the codebook'])
% Variables whose label matches idpattern are 'id' variables (kept fixed by 'randomize')
% (labels vary across waves, e.g. '1968 INTERVIEW NUMBER', '1970 INT #', '1969 INT NUMBER', '71 ID NO.', '1977 ID', '1990 INTERVEW NUMBER', 'FAMILY NUMBER', 'PERSON NUMBER 68', '1997 FAMILY IDENTIFIER', '2001 IW NUMBER')
idpattern='(^|\W)(INT|IW|INTERVIEW|INTERVEW)\W*(NUMBER|#|NO(\W|$))|(^|\W)ID(\W|$)|IDENTIFIER|FAMILY NUMBER|PERSON NUMBER|SEQUENCE NUMBER|RELATION(SHIP)? TO (HEAD|REF)|RELEASE NUMBER';
% Value labels matching missingpattern are special codes of categorical variables (for continuous variables every value-labelled code is a special code)
missingpattern='(^|\W)INAP|(^|\W)DK(\W|$)|(^|\W)NA(\W|$)|REFUS|DON''T KNOW|DO NOT KNOW|WILD CODE|MISSING';
ntype=zeros(1,3); % counts of id, categorical, continuous
for ii=1:nPSIDvariables
    name=PSIDsummary.name{ii};
    name=name{:};
    codevalues=zeros(0,1);
    codelabels=cell(0,1);
    ranges=zeros(0,2);
    rangelabels=cell(0,1);
    if isfield(PSIDdata.(name),'list_code')
        PSIDexplore.(name).list_code=PSIDdata.(name).list_code;
    end
    % Codes and ranges from the .xml codebook (thousands separators removed)
    xmlcodes=PSIDdata.(name).xmlcodes;
    for cc=1:size(xmlcodes,1)
        thisvalue=strrep(xmlcodes{cc,1},',','');
        % A labelled range, e.g. '1 - 9999998' (also negative, e.g. '-999999 - -1')
        tok=regexp(thisvalue,'^(-?\d*\.?\d+)\s*-\s*(-?\d*\.?\d+)$','tokens','once');
        if ~isempty(tok)
            ranges(end+1,:)=[str2double(tok{1}),str2double(tok{2})];
            rangelabels{end+1,1}=xmlcodes{cc,2};
        elseif ~isempty(regexp(thisvalue,'^-?\d*\.?\d+$','once'))
            % A labelled value, e.g. '0' (Inap.), '9999999' (top-code), '.00'
            codevalues(end+1,1)=str2double(thisvalue);
            codelabels{end+1,1}=xmlcodes{cc,2};
        end
    end

    label=upper(char(PSIDexplore.(name).label));
    x=PSIDexplore.(name).value2;
    if any(strcmp(name,options.idvariables)) || ~isempty(regexp(label,idpattern,'once'))
        vartype='id';
        specialcodes=zeros(0,1);
        ntype(1)=ntype(1)+1;
    elseif all(isnan(x) | ismember(x,codevalues))
        % every observed value is value-labelled
        vartype='categorical';
        ismissingcode=false(length(codevalues),1);
        for cc=1:length(codevalues)
            ismissingcode(cc)=~isempty(regexp(upper(codelabels{cc}),missingpattern,'once'));
        end
        specialcodes=codevalues(ismissingcode);
        ntype(2)=ntype(2)+1;
    else
        vartype='continuous';
        specialcodes=codevalues;
        ntype(3)=ntype(3)+1;
    end

    PSIDexplore.(name).codebook=struct('label',char(PSIDexplore.(name).label),'year',char(PSIDexplore.(name).year),'type',vartype,'width',PSIDfixedlengths(ii), ...
        'codes',struct('value',num2cell(codevalues),'label',codelabels),'ranges',ranges,'rangelabels',{rangelabels},'specialcodes',specialcodes);
end
fprintf('ImportPSIDdata: codebook classifies %i variables as id, %i as categorical, %i as continuous \n',ntype(1),ntype(2),ntype(3))
idnames={};
for ii=1:nPSIDvariables
    name=PSIDsummary.name{ii};
    if strcmp(PSIDexplore.(name{:}).codebook.type,'id')
        idnames{end+1}=name{:};
    end
end
fprintf('ImportPSIDdata: id variables (kept fixed by randomize): %s \n',strjoin(idnames,', '))

%% Randomize
PSIDexplore.datatype=options.datatype;
PSIDexplore.isInjected=false(1,nPSIDhouseholds);
if strcmp(options.datatype,'randomize')
    disp(['Import of PSID data for jobname ', jobname, ' randomizing the data'])
    % Own stream (does not touch the global rng). Its whole state (624 words) comes from a secure random
    % source, so it cannot be reproduced or brute-forced (a 32-bit seed could be). Never printed or stored.
    securerandom=java.security.SecureRandom();
    mtstate=zeros(624,1,'uint32');
    for kk=1:624
        mtstate(kk)=typecast(int32(securerandom.nextInt()),'uint32');
    end
    randstream=RandStream('mt19937ar');
    randstream.State=[mtstate;uint32(624)]; % last element is the position in the state (624: regenerate before the next draw)
    clear securerandom mtstate

    % Number of injected persons: enough that every value-labelled code of every non-id variable appears once
    nInject=0;
    for ii=1:nPSIDvariables
        name=PSIDsummary.name{ii};
        if ~strcmp(PSIDexplore.(name{:}).codebook.type,'id')
            nInject=max(nInject,length(PSIDexplore.(name{:}).codebook.codes));
        end
    end
    donors=randi(randstream,nPSIDhouseholds,1,nInject); % injected persons copy the id variables of these real persons

    % Groups for the shuffle, for each year, from that year's id variables (which randomize keeps as they are)
    idinfo=struct();
    for ii=1:nPSIDvariables
        name=PSIDsummary.name{ii};
        name=name{:};
        cb=PSIDexplore.(name).codebook;
        if strcmp(cb.type,'id') && ~isempty(regexp(strtrim(cb.year),'^\d{4}$','once'))
            yf=['y',strtrim(cb.year)];
            if ~isfield(idinfo,yf)
                idinfo.(yf)=struct('seq','','rel','','int','');
            end
            idlabel=upper(cb.label);
            if ~isempty(regexp(idlabel,'SEQUENCE NUMBER','once'))
                if isempty(idinfo.(yf).seq)
                    idinfo.(yf).seq=name;
                end
            elseif ~isempty(regexp(idlabel,'RELATION(SHIP)? TO (HEAD|REF)','once'))
                if isempty(idinfo.(yf).rel)
                    idinfo.(yf).rel=name;
                end
            elseif ~isempty(regexp(idlabel,'(^|\W)(INT|IW|INTERVIEW|INTERVEW)\W*(NUMBER|#|NO(\W|$))|(^|\W)ID(\W|$)|IDENTIFIER|FAMILY NUMBER','once'))
                if isempty(idinfo.(yf).int)
                    idinfo.(yf).int=name;
                end
            end
        end
    end
    randomizegroups=struct();
    yearfields=fieldnames(idinfo);
    nyearsby=zeros(1,3); % years grouped by: sequence number and/or relation to head; interview number only; nothing
    for yy=1:numel(yearfields)
        yf=yearfields{yy};
        grp=ones(1,nPSIDhouseholds);
        basedon={};
        if ~isempty(idinfo.(yf).seq)
            % sequence number 1-20: in a family unit this year (0: not in the data; 51-59 institution; 71-80 moved out; 81-89 died)
            seqvalue=PSIDexplore.(idinfo.(yf).seq).value2(1:nPSIDhouseholds);
            grp=grp+(seqvalue>=1 & seqvalue<=20);
            basedon{end+1}=idinfo.(yf).seq;
        end
        if ~isempty(idinfo.(yf).rel)
            % relation to head/reference person: 1 or 10 head; 2, 20, 22, 88, 90, 92 wife/spouse/partner; 0 or blank not in the data
            % (the exact codes only matter for how fine the groups are, not for correctness)
            relvalue=PSIDexplore.(idinfo.(yf).rel).value2(1:nPSIDhouseholds);
            role=3*ones(1,nPSIDhouseholds);
            role(ismember(relvalue,[1,10]))=1;
            role(ismember(relvalue,[2,20,22,88,90,92]))=2;
            role(isnan(relvalue) | relvalue==0)=4;
            grp=(grp-1)*4+role;
            basedon{end+1}=idinfo.(yf).rel;
        end
        if isempty(basedon) && ~isempty(idinfo.(yf).int)
            % interview number of the year: valid (nonzero) if in the data that year
            intvalue=PSIDexplore.(idinfo.(yf).int).value2(1:nPSIDhouseholds);
            grp=grp+(~isnan(intvalue) & intvalue~=0);
            basedon{end+1}=idinfo.(yf).int;
            nyearsby(2)=nyearsby(2)+1;
        elseif isempty(basedon)
            nyearsby(3)=nyearsby(3)+1;
        else
            nyearsby(1)=nyearsby(1)+1;
        end
        [~,~,grp]=unique(grp); % number the groups 1,2,...
        randomizegroups.(yf)=struct('group',uint8(grp(:)'),'basedon',{basedon});
    end
    clear idinfo seqvalue relvalue intvalue role grp
    fprintf('ImportPSIDdata: randomize shuffles within groups; years with groups from sequence number/relation to head: %i, from interview number only: %i, no grouping: %i (variables of years without id variables: no grouping) \n',nyearsby(1),nyearsby(2),nyearsby(3))

    randomizemerges=struct();
    nmergevars=0; nmergegroups=0; nmergecells=0; ntoofewvars=0; % for the warning about small groups
    for ii=1:nPSIDvariables
        name=PSIDsummary.name{ii};
        name=name{:};
        cb=PSIDexplore.(name).codebook;
        x=PSIDexplore.(name).value2;
        xstr=PSIDexplore.(name).value;

        if strcmp(cb.type,'id')
            xinj=x(donors);
            xstrinj=xstr(donors);
            if ~isempty(regexp(upper(cb.label),'PERSON NUMBER','once'))
                % new person numbers, larger than any real one, so that (interview number, person number) is unique
                xinj=max(x)+(1:nInject);
                for rr=1:nInject
                    xstrinj{rr}=sprintf('%*d',cb.width,xinj(rr));
                end
            end
        else
            % Shuffle every non-blank cell (valid values and special codes alike) within the groups of the variable's year
            yf=['y',strtrim(cb.year)];
            if isfield(randomizegroups,yf)
                grp=randomizegroups.(yf).group;
            else
                grp=ones(1,nPSIDhouseholds,'uint8');
            end
            % Small groups: pool the groups with fewer than options.mingroupsize non-blank cells; if the
            % pool is still too small, merge it into the largest group
            ngroup=accumarray(double(grp(~isnan(x)))',1,[double(max(grp)),1])';
            issmall=(ngroup>0 & ngroup<options.mingroupsize);
            if any(issmall)
                smallgroups=find(issmall);
                poolgroup=smallgroups(1);
                if sum(ngroup(smallgroups))<options.mingroupsize && any(ngroup>=options.mingroupsize)
                    [~,poolgroup]=max(ngroup.*(~issmall));
                end
                if numel(smallgroups)>1 || poolgroup~=smallgroups(1)
                    grp(ismember(grp,smallgroups))=poolgroup;
                    randomizemerges.(name)=[smallgroups(:),poolgroup*ones(numel(smallgroups),1)];
                    nmergevars=nmergevars+1;
                    nmergegroups=nmergegroups+numel(smallgroups);
                    nmergecells=nmergecells+sum(ngroup(smallgroups));
                end
                if sum(~isnan(x))<options.mingroupsize
                    ntoofewvars=ntoofewvars+1;
                end
            end
            for gg=1:max(grp)
                shufflepos=find(grp==gg & ~isnan(x));
                shufflefrom=shufflepos(randperm(randstream,numel(shufflepos)));
                x(shufflepos)=x(shufflefrom);
                xstr(shufflepos)=xstr(shufflefrom);
            end
            % Valid (non-special) values, to be jittered
            validpos=find(~isnan(x) & ~ismember(x,cb.specialcodes));
            nvalid=length(validpos);
            if strcmp(cb.type,'continuous') && options.noisewindow>0 && nvalid>1
                % Jitter: the value of rank i is replaced by a uniform draw from the gap between adjacent order
                % statistics [xsorted(j),xsorted(j+1)], j=1,...,ngaps=nvalid-1, where j is i plus a uniform offset
                % in -hh,...,hh, reflected back at the ends. Reflection makes the choice of gap symmetric between i
                % and j, so every gap gets one value in expectation: the jittered data keep the shape of the real
                % distribution, including its tails, and stay within the real min and max.
                [xsorted,sortind]=sort(x(validpos));
                ngaps=nvalid-1;
                hh=min(max(1,round(options.noisewindow*nvalid)),ngaps); % hh<=ngaps, so one reflection suffices
                jj=min(1:nvalid,ngaps)+floor(rand(randstream,1,nvalid)*(2*hh+1))-hh;
                jj(jj<1)=1-jj(jj<1);
                jj(jj>ngaps)=2*ngaps+1-jj(jj>ngaps);
                xnew=xsorted(jj)+rand(randstream,1,nvalid).*(xsorted(jj+1)-xsorted(jj));
                if all(xsorted==round(xsorted))
                    xnew=round(xnew);
                end
                % never turn a valid value into a special code
                xnew(ismember(xnew,cb.specialcodes))=xsorted(ismember(xnew,cb.specialcodes));
                x(validpos(sortind))=xnew;
            end
            for jj=validpos
                if x(jj)==round(x(jj))
                    xstr{jj}=sprintf('%*d',cb.width,x(jj));
                else
                    xstr{jj}=sprintf('%*s',cb.width,num2str(x(jj),cb.width));
                end
            end
            % Injected persons: the value-labelled codes, then randomized values from the real persons
            ncodes=length(cb.codes);
            xinj=zeros(1,nInject);
            xstrinj=cell(1,nInject);
            fillfrom=randi(randstream,nPSIDhouseholds,1,nInject);
            for rr=1:nInject
                if rr<=ncodes
                    xinj(rr)=cb.codes(rr).value;
                    if xinj(rr)==round(xinj(rr))
                        xstrinj{rr}=sprintf('%*d',cb.width,xinj(rr));
                    else
                        xstrinj{rr}=sprintf('%*s',cb.width,num2str(xinj(rr),cb.width));
                    end
                else
                    xinj(rr)=x(fillfrom(rr));
                    xstrinj{rr}=xstr{fillfrom(rr)};
                end
            end
        end
        PSIDexplore.(name).value2=[x,xinj];
        PSIDexplore.(name).value=[xstr,xstrinj];
    end
    PSIDexplore.isInjected=[false(1,nPSIDhouseholds),true(1,nInject)];
    PSIDexplore.randomizegroups=randomizegroups;
    PSIDexplore.randomizemerges=randomizemerges;
    if nmergevars>0 || ntoofewvars>0
        warning('ImportPSIDdata: randomize merged %i groups with fewer than %i non-blank cells (%i cells in all, in %i variables) into larger groups; %i variables have fewer than %i non-blank cells in all, so are shuffled as one small group',nmergegroups,options.mingroupsize,nmergecells,nmergevars,ntoofewvars,options.mingroupsize)
    end
    clear randstream
    fprintf('ImportPSIDdata: randomized data, %i injected persons appended (flagged by isInjected) \n',nInject)
end

%%
output1=PSIDexplore;

disp(['Finished import of PSID data (options.datatype=''',options.datatype,''')'])









