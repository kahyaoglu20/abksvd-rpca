function timing_idle(datasetRoot, outRoot, libRoot, methods, params)
% TIMING_IDLE  Per-frame cost of the MATLAB baselines on the three IOM videos timed by
% experiments/timing_idle.py (parking, sofa, streetLight), one computational thread,
% idle machine, run after the Python timing has finished (J6, partial).
%   matlab -batch "addpath('<pkg>/experiments/baselines'); timing_idle('<cdnet>/dataset', '<out>', '<baselines>')"
%   timing_idle(..., {'orpca', 'incpcp'}, {struct('lambda', a), struct('lambda', b)})
% Writes <out>/<method>_timing/intermittentObjectMotion_<video>.txt (seconds per frame).
maxNumCompThreads(1);
if nargin < 4, methods = {'grasta', 'norst'}; end
if nargin < 5, params = repmat({struct()}, 1, numel(methods)); end
videos = {'parking', 'sofa', 'streetLight'};
for m = 1:numel(methods)
    for v = 1:numel(videos)
        t0 = tic;
        run_baseline(methods{m}, fullfile(datasetRoot, 'intermittentObjectMotion', videos{v}), outRoot, ...
                     libRoot, params{m});
        fprintf('%s %s done in %.0f s\n', methods{m}, videos{v}, toc(t0));
    end
end
end
