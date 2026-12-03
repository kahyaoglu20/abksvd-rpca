function e10_family(libRoot, outCsv, quick)
% E10 (J11 §3.2): the leverage law across the estimator family, on synthetic scenes.
%
%   e10_family(<baselines root>, <out.csv>)
%
% Scene: the E1 generator (experiments/absorption_lib.py, Scene with activity 1) ported here:
% 120x160 grid, mean image + two drifting smooth patterns, i.i.d. Gaussian noise sigma = 0.012,
% values in [0, 1]. One 8x8 target of contrast 30 sigma = 0.36 stops at t0 in {200, 400, 800};
% 5 seeds; the same scene stream for every t0 of a seed (common random numbers).
%
% Estimators exactly as in run_baseline.m (authors' code, LRSLibrary copies):
%   OR-PCA  solve_proj2 + update_col (basis 10, lambda1 = 1/sqrt(d), lambda2 = 0.08, no forgetting)
%   GRASTA  grasta_stream (rank 5, training on the first 100 frames, then constant step 1e-2)
% Absorption: median |x - b| over the target below the method's native threshold (OR-PCA:
% lambda2; GRASTA: 0.2) for 5 consecutive frames; D counted in frames after t0.
% OR-PCA also logs its realised gain g_t = v_t' (A_t + lambda1/T I)^{-1} v_t for the pathwise
% prediction of the law (generic gain, Corollary 1).

H = 120; W = 160; d = H * W; sigma = 0.012; side = 8; contrast = 30 * sigma;
T0S = [200 400 800]; SEEDS = 1:5; HORIZON = 2000; HOLD = 5;
if nargin > 2 && quick, T0S = 200; SEEDS = 1; HORIZON = 300; end
addpath(fullfile(libRoot, 'lrslibrary', 'algorithms', 'rpca', 'STOC-RPCA'));
addpath(fullfile(libRoot, 'lrslibrary', 'algorithms', 'st', 'GRASTA'));
[yy, xx] = ndgrid(0:H - 1, 0:W - 1);
meanimg = 0.45 + 0.08 * cos(2 * pi * xx / W) .* cos(pi * yy / H) + 0.05 * sin(pi * xx / W);
p1 = cos(pi * yy / H); p2 = cos(2 * pi * xx / W + 0.3) .* sin(pi * yy / H);
P = [p1(:) / norm(p1(:)), p2(:) / norm(p2(:))] * sqrt(H * W);
amp = [0.03; 0.02]; period = [420; 690];
om = false(H, W); r0 = H / 2 - side / 2; c0 = W / 2 - side / 2;
om(r0 + 1:r0 + side, c0 + 1:c0 + side) = true; om = om(:);
fid = fopen(outCsv, 'w');
fprintf(fid, 'method,seed,t0,measured,pred_apriori,pred_path\n');
for seed = SEEDS
    for t0 = T0S
        T = t0 + HORIZON;
        rng(seed);
        phase = 2 * pi * rand(2, 1);
        noise = sigma * randn(d, T, 'single');      % column-major: the same first columns for every t0
        frame = @(t) meanimg(:) + P * (amp .* sin(2 * pi * t ./ period + phase)) + double(noise(:, t));
        % ------------------------------------------------------------------ OR-PCA
        r = 10; lambda1 = 1 / sqrt(d); lambda2 = 0.08;
        rng(0); L = rand(d, r); A = zeros(r); B = zeros(d, r);
        below = 0; meas = -1; gain = zeros(T, 1);
        for t = 1:T
            x = frame(t);
            if t > t0, x(om) = x(om) + contrast; end
            [v, s] = solve_proj2(x, L, lambda1, lambda2);
            A = A + v * v';
            B = B + (x - s) * v';
            gain(t) = v' * ((A + (lambda1 / T) * eye(r)) \ v);
            L = update_col_local(L, A, B, lambda1 / T);
            if t > t0
                e = x - L * v;
                below = (median(abs(e(om))) < lambda2) * (below + 1);
                if below >= HOLD, meas = t - t0 - HOLD; break; end
            end
        end
        kap = lambda2 / sigma; gam = contrast / sigma;
        apr = t0 * (exp((gam - kap) / (kap * r)) - 1);
        path = ramp(gain(t0 + 1:end), contrast, lambda2);
        fprintf(fid, 'orpca,%d,%d,%d,%.1f,%d\n', seed, t0, meas, apr, path);
        % ------------------------------------------------------------------ GRASTA
        OPTIONS = struct('RANK', 5, 'rho', 1.8, 'ITER_MAX', 20, 'ITER_MIN', 20, 'USE_MEX', 0, ...
                         'CONSTANT_STEP', 0, 'MAX_LEVEL', 20, 'MAX_MU', 10000, 'MIN_MU', 1, ...
                         'DIM_M', d, 'QUIET', 1);
        OPTS = struct(); status.init = 0; U = zeros(1);
        rng(0);
        train = zeros(d, 100);
        for i = 1:100, train(:, i) = frame(i); end
        for cyc = 1:10
            for i = randperm(100)
                [U, status, OPTS] = grasta_stream(train(:, i), (1:d)', U, status, OPTIONS, OPTS);
            end
        end
        OPTS.MAX_ITER = 20; OPTIONS.CONSTANT_STEP = 1e-2;
        below = 0; meas = -1;
        for t = 1:T
            x = frame(t);
            if t > t0, x(om) = x(om) + contrast; end
            [U, status, OPTS] = grasta_stream(x, (1:d)', U, status, OPTIONS, OPTS);
            if t > t0
                e = x - U * status.w * status.SCALE;
                below = (median(abs(e(om))) < 0.2) * (below + 1);
                if below >= HOLD, meas = t - t0 - HOLD; break; end
            end
        end
        fprintf(fid, 'grasta,%d,%d,%d,NaN,-1\n', seed, t0, meas);
        fprintf('seed %d t0 %d done\n', seed, t0);
    end
end
fclose(fid);
end

function D = ramp(g, contrast, lambda2)
% Pathwise generic-gain law: delta grows by g_t * innovation, soft innovation lambda2 while the
% residual exceeds lambda2; absorbed (residual below the native threshold lambda2) when the ramp
% has removed contrast - lambda2.
delta = 0; D = -1;
for k = 1:numel(g)
    if contrast - delta < lambda2, D = k - 1; return; end
    delta = delta + g(k) * lambda2;
end
end

function L = update_col_local(L, A, B, lambda1)
% STOC-RPCA's update_col, verbatim (as update_col_orpca in run_baseline.m).
[~, ncol] = size(L);
A = A + lambda1 * eye(ncol, ncol);
for j = 1:ncol
    bj = B(:, j); lj = L(:, j); aj = A(:, j);
    temp = (bj - L * aj) / A(j, j) + lj;
    L(:, j) = temp / max(norm(temp), 1);
end
end
