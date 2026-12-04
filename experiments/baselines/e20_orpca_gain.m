function e20_orpca_gain(libRoot, outCsv)
% E20 (J13 §3): OR-PCA's absorption times of E10 with the gain between frames.
%
%   e20_orpca_gain(<baselines root>, <out.csv>)
%
% Same scenes, seeds and code as e10_family.m (OR-PCA part), so the measured times must reproduce E10's. Next to the scalar pathwise
% prediction (gain v_t'(A_t + eps I)^{-1} v_t) it evaluates the full recursion: the extra loading of a target pixel solves
% beta (A_t + eps I) = sum_s y_s v_s', y_s the learned value (fit plus the residual clipped at lambda2), and the fit of frame t is beta v_t.

H = 120; W = 160; d = H * W; sigma = 0.012; side = 8; contrast = 30 * sigma;
T0S = [200 400 800]; SEEDS = 1:5; HORIZON = 2000; HOLD = 5; EXTRA = 400;
addpath(fullfile(libRoot, 'lrslibrary', 'algorithms', 'rpca', 'STOC-RPCA'));
[yy, xx] = ndgrid(0:H - 1, 0:W - 1);
meanimg = 0.45 + 0.08 * cos(2 * pi * xx / W) .* cos(pi * yy / H) + 0.05 * sin(pi * xx / W);
p1 = cos(pi * yy / H); p2 = cos(2 * pi * xx / W + 0.3) .* sin(pi * yy / H);
P = [p1(:) / norm(p1(:)), p2(:) / norm(p2(:))] * sqrt(H * W);
amp = [0.03; 0.02]; period = [420; 690];
om = false(H, W); r0 = H / 2 - side / 2; c0 = W / 2 - side / 2;
om(r0 + 1:r0 + side, c0 + 1:c0 + side) = true; om = om(:);
fid = fopen(outCsv, 'w');
fprintf(fid, 'seed,t0,measured,scalar,vector\n');
for seed = SEEDS
    for t0 = T0S
        T = t0 + HORIZON;
        rng(seed);
        phase = 2 * pi * rand(2, 1);
        noise = sigma * randn(d, T, 'single');
        frame = @(t) meanimg(:) + P * (amp .* sin(2 * pi * t ./ period + phase)) + double(noise(:, t));
        r = 10; lambda1 = 1 / sqrt(d); lambda2 = 0.08;
        rng(0); L = rand(d, r); A = zeros(r); B = zeros(d, r);
        below = 0; meas = -1; last = T;
        delta = 0; scal = -1; by = zeros(1, r); beta = zeros(1, r); vec = -1;
        for t = 1:T
            x = frame(t);
            if t > t0, x(om) = x(om) + contrast; end
            [v, s] = solve_proj2(x, L, lambda1, lambda2);
            A = A + v * v';
            B = B + (x - s) * v';
            R = A + (lambda1 / T) * eye(r);
            if t > t0
                % scalar form, as ramp() in e10_family.m
                if scal < 0
                    if contrast - delta < lambda2, scal = t - t0 - 1; else, delta = delta + (v' * (R \ v)) * lambda2; end
                end
                fit = beta * v;
                if vec < 0 && contrast - fit < lambda2, vec = t - t0 - 1; end
                by = by + (fit + min(contrast - fit, lambda2)) * v';
                beta = by / R;
            end
            L = update_col_local(L, A, B, lambda1 / T);
            if t > t0 && meas < 0
                e = x - L * v;
                below = (median(abs(e(om))) < lambda2) * (below + 1);
                if below >= HOLD, meas = t - t0 - HOLD; last = min(T, t + EXTRA); end
            end
            if (meas >= 0 && scal >= 0 && vec >= 0) || t >= last, break; end
        end
        fprintf(fid, '%d,%d,%d,%d,%d\n', seed, t0, meas, scal, vec);
        fprintf('seed %d t0 %d done: %d %d %d\n', seed, t0, meas, scal, vec);
    end
end
fclose(fid);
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
