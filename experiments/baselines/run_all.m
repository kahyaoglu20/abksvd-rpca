function run_all(method, datasetRoot, outRoot, libRoot, categories, params)
% RUN_ALL  run_baseline over every video of the given CDnet categories (J3).
% Videos whose timing file already exists are skipped, so an interrupted run resumes.
% params (optional) is passed to run_baseline (e.g. struct('lambda', 0.04), J03 amendment 3).
%   matlab -batch "maxNumCompThreads(1); addpath('<pkg>/experiments/baselines'); ...
%                  run_all('grasta', '<cdnet>/dataset', '<out>', '<baselines>', {'intermittentObjectMotion'})"
maxNumCompThreads(1);
if nargin < 6, params = struct(); end
for c = 1:numel(categories)
    cat = categories{c};
    entries = dir(fullfile(datasetRoot, cat));
    entries = entries([entries.isdir] & ~startsWith({entries.name}, '.'));
    for v = 1:numel(entries)
        name = entries(v).name;
        done = fullfile(outRoot, [method '_timing'], [cat '_' name '.txt']);
        if exist(done, 'file'), continue; end
        t0 = tic;
        run_baseline(method, fullfile(datasetRoot, cat, name), outRoot, libRoot, params);
        fprintf('%s %s/%s done in %.0f s\n', method, cat, name, toc(t0));
    end
end
end
