function validate_cdnet_matlab(datasetPath, binaryRoot, codePath, outFile, categories)
% Confusion matrices from the OFFICIAL CDnet 2014 MATLAB code, for checking
% abksvd.eval.cdnet against it. Calls processVideoFolder.m (unmodified; its
% TODO hooks are commented out, so it only compares masks with ground truth).
%
%   matlab -batch "addpath('pkg/experiments'); validate_cdnet_matlab('<dataset>', '<masks root>', ...
%                  '<MatlabCode2014/matlab>', 'cm_matlab.csv', {'intermittentObjectMotion','baseline'})"
addpath(codePath);
fid = fopen(outFile, 'w');
fprintf(fid, 'category,video,TP,FP,FN,TN,SE\n');
for c = 1:numel(categories)
    cat = categories{c};
    entries = dir(fullfile(datasetPath, cat));
    entries = entries([entries.isdir] & ~startsWith({entries.name}, '.'));
    for v = 1:numel(entries)
        name = entries(v).name;
        cm = processVideoFolder(fullfile(datasetPath, cat, name), fullfile(binaryRoot, cat, name));
        fprintf(fid, '%s,%s,%d,%d,%d,%d,%d\n', cat, name, cm);
    end
end
fclose(fid);
end
