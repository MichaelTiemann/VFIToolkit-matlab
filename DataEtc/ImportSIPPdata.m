function output=ImportSIPPdata(datfile,dctfile,varnames,options)
% Imports SIPP (Survey of Income and Program Participation) public-use microdata, as distributed by the NBER
% (https://data.nber.org/sipp/), into a MATLAB struct.
%
% Usage:
%   SIPPdata=ImportSIPPdata('./raw/sipp93fp.zip','./raw/sip93fp.dct',{'suseqnum','sex','age_*','ernam1*'})
%
% Inputs:
%   datfile:  the fixed-width data file, either the .dat itself or the NBER .zip that contains it (the
%             .zip is unzipped to a temporary folder, which is deleted again at the end). Some NBER zips are
%             rejected by MATLAB's unzip ('Invalid ZIP file'; e.g. the 1993 sipp93fp.zip and sipp93t1.zip have
%             a malformed extra field); unzip those with another tool (e.g. Info-ZIP unzip, 7-Zip) and pass the .dat.
%   dctfile:  the NBER Stata dictionary for that data file (e.g. sip93fp.dct). It gives the column, width,
%             type, implied decimals and label of every variable.
%   varnames: cell array of the variables to import (names as in the .dct file). A '*' in a name is a
%             wildcard, so 'ernam1*' gives ernam101,...,ernam136. Use {} (or omit) to import every variable.
%             It is an error to ask for a name that matches no variable.
%
% Optional:
%   options.nrecordsperchunk=10000: the data file is read this many records at a time (keeps memory
%             use down for big files: the 1993 full panel is 886MB unzipped).
%
% Output is a struct with one field per variable. Each variable has
%   .value:    numeric variables: N-by-1 double (NaN where the field is blank or not a number);
%              string variables (type str# in the .dct): N-by-1 string array
%   .label:    the variable label from the .dct file
%   .column, .width, .decimals: where the variable sits in the record, and its implied decimals
% and output.nrecords is the number of records N.
%
% The NBER dictionaries comment out variables beyond Stata's old variable limit with '*#' at the start of the
% line (in the 1993 full panel this includes the monthly earnings, hours and weeks variables). These are
% variables in the data like any other, so ImportSIPPdata reads them as well.
%
% Implied decimals follow Stata's infile rule: a format %w.df on a field with no decimal point in it means the
% last d digits are decimals (e.g. %12.4f on 000060770227 is 6077.0227). A field that contains a decimal point
% is read as written.
%
% A last line that is just DOS end-of-file padding (Ctrl-Z and NULs, as at the end of the 1993 full panel file)
% is not a record, and is skipped.

if ~exist('varnames','var')
    varnames={};
end
if ~exist('options','var')
    options=struct();
end
if ~isfield(options,'nrecordsperchunk')
    options.nrecordsperchunk=10000;
end
if ischar(varnames) || isstring(varnames)
    varnames=cellstr(varnames);
end

if exist(dctfile,'file')~=2
    error('ImportSIPPdata: cannot find the dictionary file %s',dctfile)
end
if exist(datfile,'file')~=2
    error('ImportSIPPdata: cannot find the data file %s',datfile)
end

%% Parse the .dct dictionary
% Each variable is one line of the form
%   _column(431 )   byte tm8214      %2f "Check item T14"
% possibly commented out with a leading '*#'. Types are byte/int/long/float/double (numeric) or str# (string).
dcttext=fileread(dctfile);
dctlines=regexp(dcttext,'\r?\n','split');
dct_name={};
dct_column=[];
dct_width=[];
dct_decimals=[];
dct_isstring=false(0,1);
dct_label={};
for ll=1:numel(dctlines)
    thisline=strtrim(dctlines{ll});
    if length(thisline)>=2 && strcmp(thisline(1:2),'*#')
        thisline=strtrim(thisline(3:end));
    end
    % No optional groups in the pattern (MATLAB's regexp drops the token of an optional group that does not
    % match, which would shift the tokens); the decimals token is '' when the format has none
    tok=regexp(thisline,'^_column\(\s*(\d+)\s*\)\s+(\S+)\s+(\S+)\s+%(\d+)\.?(\d*)([a-z])','tokens','once');
    if isempty(tok)
        continue
    end
    dct_column(end+1,1)=str2double(tok{1}); %#ok<AGROW>
    dct_isstring(end+1,1)=strncmp(tok{2},'str',3) || strcmp(tok{6},'s'); %#ok<AGROW>
    dct_name{end+1,1}=tok{3}; %#ok<AGROW>
    dct_width(end+1,1)=str2double(tok{4}); %#ok<AGROW>
    if isempty(tok{5})
        dct_decimals(end+1,1)=0; %#ok<AGROW>
    else
        dct_decimals(end+1,1)=str2double(tok{5}); %#ok<AGROW>
    end
    labtok=regexp(thisline,'"(.*)"','tokens','once');
    if isempty(labtok)
        dct_label{end+1,1}=''; %#ok<AGROW>
    else
        dct_label{end+1,1}=strtrim(labtok{1}); %#ok<AGROW>
    end
end
if isempty(dct_name)
    error('ImportSIPPdata: found no variables (lines starting _column(...)) in %s',dctfile)
end
[~,firstuse]=unique(dct_name,'stable');
if numel(firstuse)<numel(dct_name)
    dupnames=dct_name(setdiff(1:numel(dct_name),firstuse));
    error('ImportSIPPdata: %s defines some variables more than once (e.g. %s)',dctfile,dupnames{1})
end

%% Which variables to import
if isempty(varnames)
    whichvars=(1:numel(dct_name))';
else
    whichvars=[];
    for vv=1:numel(varnames)
        pattern=['^',regexprep(regexptranslate('escape',varnames{vv}),'\\\*','.*'),'$'];
        matches=find(~cellfun(@isempty,regexp(dct_name,pattern,'once')));
        if isempty(matches)
            error('ImportSIPPdata: no variable in %s matches ''%s''',dctfile,varnames{vv})
        end
        whichvars=[whichvars; matches]; %#ok<AGROW>
    end
    whichvars=unique(whichvars,'stable');
end
for vv=whichvars'
    if ~isvarname(dct_name{vv})
        error('ImportSIPPdata: variable name ''%s'' in %s is not a valid MATLAB field name',dct_name{vv},dctfile)
    end
end

%% If given the .zip, unzip it to a temporary folder (deleted again at the end)
[~,~,datext]=fileparts(datfile);
if strcmpi(datext,'.zip')
    tempfolder=tempname;
    mkdir(tempfolder);
    cleanuptemp=onCleanup(@() rmdir(tempfolder,'s'));
    unzippedfiles=unzip(datfile,tempfolder);
    if numel(unzippedfiles)~=1
        error('ImportSIPPdata: %s contains %d files; it should contain just the one fixed-width data file',datfile,numel(unzippedfiles))
    end
    datfile_read=unzippedfiles{1};
else
    datfile_read=datfile;
end

%% Record length (records are fixed-width lines, ending in LF or CR LF)
fid=fopen(datfile_read,'r');
cleanupfid=onCleanup(@() fclose(fid));
firstbytes=fread(fid,1e6,'*uint8');
firstLF=find(firstbytes==10,1,'first');
if isempty(firstLF)
    error('ImportSIPPdata: found no line end in the first 1MB of %s, so cannot tell its record length',datfile_read)
end
reclen=firstLF; % bytes per record, including the line end
if firstLF>=2 && firstbytes(firstLF-1)==13
    nlineend=2;
else
    nlineend=1;
end
fileinfo=dir(datfile_read);
if mod(fileinfo.bytes,reclen)~=0
    error('ImportSIPPdata: %s is %d bytes, which is not a whole number of records of %d bytes (the length of the first record), so it cannot be read as fixed-width',datfile_read,fileinfo.bytes,reclen)
end
nrec=fileinfo.bytes/reclen;
% Some files end with DOS end-of-file padding: a last 'record' that is just a Ctrl-Z (byte 26) and NULs (byte 0),
% e.g. the 1993 full panel file has 62722 lines for its 62721 records. Such a record holds no data, so drop it.
fseek(fid,(nrec-1)*reclen,'bof');
lastrecord=fread(fid,reclen-nlineend,'*uint8');
if all(lastrecord==0 | lastrecord==26)
    nrec=nrec-1;
    fprintf('ImportSIPPdata: the last line of %s is end-of-file padding (Ctrl-Z and NULs), not a record; it is skipped\n',datfile_read)
end
lastcol=max(dct_column(whichvars)+dct_width(whichvars)-1);
if lastcol>reclen-nlineend
    error('ImportSIPPdata: %s has a variable ending in column %d, but records in %s are only %d characters long',dctfile,lastcol,datfile_read,reclen-nlineend)
end

%% Read the data in chunks of records, building each variable from its own columns
fprintf('ImportSIPPdata: reading %d variables for %d records from %s\n',numel(whichvars),nrec,datfile)
values=cell(numel(whichvars),1);
for vv=1:numel(whichvars)
    if dct_isstring(whichvars(vv))
        values{vv}=strings(nrec,1);
    else
        values{vv}=nan(nrec,1);
    end
end
frewind(fid);
recsdone=0;
while recsdone<nrec
    nthischunk=min(options.nrecordsperchunk,nrec-recsdone);
    raw=fread(fid,[reclen,nthischunk],'*uint8'); % one record per column
    if size(raw,2)~=nthischunk
        error('ImportSIPPdata: could only read %d of %d records from %s',recsdone+size(raw,2),nrec,datfile_read)
    end
    if any(raw(reclen,:)~=10) || (nlineend==2 && any(raw(reclen-1,:)~=13))
        error('ImportSIPPdata: %s does not have records of equal length (a record near record %d does not end where the first record does)',datfile_read,recsdone+1)
    end
    therecs=recsdone+(1:nthischunk)';
    for vv=1:numel(whichvars)
        cols=dct_column(whichvars(vv)):(dct_column(whichvars(vv))+dct_width(whichvars(vv))-1);
        if dct_isstring(whichvars(vv))
            values{vv}(therecs)=strtrim(string(char(raw(cols,:)')));
        else
            % Build the number one character at a time. Blanks are skipped; a field that is all blank is NaN; a
            % minus sign makes it negative; digits after a decimal point are decimals; any other character makes
            % the field NaN. With no decimal point, the format's implied decimals apply.
            v=zeros(nthischunk,1);
            anydigit=false(nthischunk,1);
            isneg=false(nthischunk,1);
            isbad=false(nthischunk,1);
            hasdot=false(nthischunk,1);
            ndigitsafterdot=zeros(nthischunk,1);
            for cc=cols
                ch=raw(cc,:)';
                isdigit=(ch>=48) & (ch<=57);
                v(isdigit)=10*v(isdigit)+double(ch(isdigit))-48;
                ndigitsafterdot=ndigitsafterdot+(isdigit & hasdot);
                anydigit=anydigit | isdigit;
                isbad=isbad | (ch==46 & hasdot) | (ch==45 & anydigit); % a second decimal point, or a minus sign after digits
                hasdot=hasdot | (ch==46);
                isneg=isneg | (ch==45);
                isbad=isbad | ~(isdigit | ch==32 | ch==45 | ch==46);
            end
            v(hasdot)=v(hasdot)./10.^ndigitsafterdot(hasdot);
            if dct_decimals(whichvars(vv))>0
                v(~hasdot)=v(~hasdot)/10^dct_decimals(whichvars(vv));
            end
            v(isneg)=-v(isneg);
            v(~anydigit | isbad)=NaN;
            values{vv}(therecs)=v;
        end
    end
    recsdone=recsdone+nthischunk;
end
clear cleanupfid % close the data file before deleting any temporary folder it sits in
if exist('cleanuptemp','var')
    clear cleanuptemp % delete the temporary folder of the unzipped data
end

%% Assemble the output
output=struct();
output.nrecords=nrec;
for vv=1:numel(whichvars)
    thisvar=whichvars(vv);
    output.(dct_name{thisvar}).value=values{vv};
    output.(dct_name{thisvar}).label=dct_label{thisvar};
    output.(dct_name{thisvar}).column=dct_column(thisvar);
    output.(dct_name{thisvar}).width=dct_width(thisvar);
    output.(dct_name{thisvar}).decimals=dct_decimals(thisvar);
end

end
