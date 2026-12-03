function run_baseline(method, videoDir, outRoot, libRoot, params)
% RUN_BASELINE  Stream one CDnet video through an online RPCA baseline (J3).
%
%   run_baseline('grasta'|'orpca'|'norst'|'incpcp', <dataset>/<category>/<video>, <outRoot>, <baselines root>)
%   run_baseline(..., params)   params.lambda: OR-PCA lambda2 / incPCP lambda (J3 amendment 3);
%                               params.full = true: full resolution (validation only)
%                               params.max_cells: grid budget (default 20 000; J11 E14 uses 80 000,
%                               the budget of abksvd's front end)
%                               params.native_only = true: write only the native masks (J11 E14)
%
% Same input as abksvd: luma (rgb2gray), box-filtered to <= 20 000 cells with
% the same factor rule, values in [0,255] (GRASTA and OR-PCA get [0,1], as
% in their authors' demos). Masks are written only for the temporal ROI, at
% full resolution (nearest neighbour, border replicated), in two variants:
%   <outRoot>/<method>_native/<category>/<video>/bin%06d.png  - the method's own rule
%   <outRoot>/<method>_common/<category>/<video>/bin%06d.png  - |e| > 3.8906 * 1.4826 * MAD(e)
% (the common rule is the global-threshold part of abksvd's detector, P_fa 1e-4).
% Per-frame compute time (I/O excluded) goes to <outRoot>/<method>_timing/<category>_<video>.txt.
%
% Methods and parameters (authors' demos unless stated; see paper/steps/J03_baselines.md):
%   grasta - He, Balzano, Szlam 2012 (code: LRSLibrary copy of the authors' grasta_stream):
%            rank 5, rho 1.8, 20 ADMM iterations, adaptive-step training (10 cycles on up to
%            100 pre-ROI frames), constant step 1e-2 when tracking, all pixels observed;
%            native rule |s| > 0.2 on [0,1] frames (authors' demo threshold).
%   orpca  - Feng, Xu, Yan 2013 (LRSLibrary STOC-RPCA core, solve_proj2/update_col):
%            lambda1 = lambda2 = 1/sqrt(d), basis size 10 (the wrapper's "number of frames"
%            is replaced, see J03), no forgetting; native rule s ~= 0. lambda2 = params.lambda
%            when given (tuning budget, J03 amendments 2-3).
%   norst  - Narayanamurthy & Vaswani 2018 (authors' NORST_real.m per-frame loop, streamed):
%            init by ncrpca on up to 400 pre-ROI frames, rank 40, ev_thresh 2e-3, K 3,
%            alpha 60; native rule = the support estimate T_hat; the first tracked frame
%            (NORST_real skips it) is processed too. Common rule on (I - P P')(x - mu).
%   incpcp - Rodriguez & Wohlberg 2016 (JMIV), RE-IMPLEMENTATION of Algorithm 2 from the
%            authors' preprint (no code obtainable): rank 1, k0 = 1 (thin-QR start), 2 inner
%            loops, window bL = 150 (downdate of the oldest column), non-increasing-rank
%            incSVD / repSVD / dwnSVD as eqs. (16)-(36); [0,1] frames; lambda = params.lambda
%            (not stated in the paper). The abrupt-change re-initialisation (line 8) is omitted
%            (tau not stated). Native rule: per-frame unimodal (Rosin) threshold of |S| (Sec. 6.2).

if strcmp(method, 'selftest_incpcp'), selftest_incpcp(); return; end
if nargin < 5, params = struct(); end
kappa = 3.890591886413094;          % Phi^{-1}(1 - 1e-4/2)
roi = load_roi(videoDir);
files = dir(fullfile(videoDir, 'input', 'in*.jpg'));
if isempty(files), files = dir(fullfile(videoDir, 'input', 'in*.png')); end   % J12 clean datasets (PNG)
files = sort({files.name});
first = roi(1); last = roi(2);
im = imread(fullfile(videoDir, 'input', files{1}));
[H, W, ~] = size(im);
max_cells = 20000;
if isfield(params, 'max_cells'), max_cells = params.max_cells; end
f = max(1, ceil(sqrt(H * W / max_cells)));
if isfield(params, 'full') && params.full, f = 1; end
h = floor(H / f); w = floor(W / f); d = h * w;
[~, video] = fileparts(videoDir);
[~, category] = fileparts(fileparts(videoDir));
outN = fullfile(outRoot, [method '_native'], category, video);
outC = fullfile(outRoot, [method '_common'], category, video);
outT = fullfile(outRoot, [method '_timing']);
if isfield(params, 'native_only') && params.native_only, outC = ''; end
cellfun(@(p) mkdir_quiet(p), {outN, outC, outT});
readf = @(i) grid_frame(fullfile(videoDir, 'input', files{i}), f, h, w);
times = zeros(last - first + 1, 1);

switch method
    case 'grasta'
        addpath(fullfile(libRoot, 'lrslibrary', 'algorithms', 'st', 'GRASTA'));
        OPTIONS = struct('RANK', 5, 'rho', 1.8, 'ITER_MAX', 20, 'ITER_MIN', 20, 'USE_MEX', 0, ...
                         'CONSTANT_STEP', 0, 'MAX_LEVEL', 20, 'MAX_MU', 10000, 'MIN_MU', 1, ...
                         'DIM_M', d, 'QUIET', 1);
        OPTS = struct(); status.init = 0; U = zeros(1);
        ntrain = min(100, first - 1);
        rng(0);
        train = zeros(d, ntrain);
        for i = 1:ntrain, train(:, i) = readf(i) / 255; end
        for cyc = 1:10
            for i = randperm(ntrain)
                [U, status, OPTS] = grasta_stream(train(:, i), (1:d)', U, status, OPTIONS, OPTS);
            end
        end
        OPTS.MAX_ITER = 20; OPTIONS.CONSTANT_STEP = 1e-2;
        for i = 1:last
            x = readf(i) / 255;
            t0 = tic;
            [U, status, OPTS] = grasta_stream(x, (1:d)', U, status, OPTIONS, OPTS);
            b = U * status.w * status.SCALE;
            e = x - b;
            native = abs(e) > 0.2;
            dt = toc(t0);
            if i >= first
                times(i - first + 1) = dt;
                write_masks(native, common_rule(e, kappa), i, outN, outC, f, h, w, H, W);
            end
        end
    case 'orpca'
        addpath(fullfile(libRoot, 'lrslibrary', 'algorithms', 'rpca', 'STOC-RPCA'));
        r = 10; lambda1 = 1 / sqrt(d); lambda2 = lambda1;
        if isfield(params, 'lambda'), lambda2 = params.lambda; end
        rng(0);
        L = rand(d, r); A = zeros(r); B = zeros(d, r);
        for i = 1:last
            x = readf(i) / 255;
            t0 = tic;
            [v, s] = solve_proj2(x, L, lambda1, lambda2);
            A = A + v * v';
            B = B + (x - s) * v';
            L = update_col_orpca(L, A, B, lambda1 / last);
            b = L * v;
            e = x - b;
            native = s ~= 0;
            dt = toc(t0);
            if i >= first
                times(i - first + 1) = dt;
                write_masks(native, common_rule(e, kappa), i, outN, outC, f, h, w, H, W);
            end
        end
    case 'norst'
        addpath(fullfile(libRoot, 'NORST'));
        addpath(fullfile(libRoot, 'NORST', 'YALL1_v1.4'));
        addpath(fullfile(libRoot, 'ReProCS', 'PROPACK'));
        rank_init = 40; ev_thresh = 2e-3; K = 3; alpha = 60;
        ttrain = min(400, first - 1);
        train = zeros(d, ttrain);
        for i = 1:ttrain, train(:, i) = readf(i); end
        Linit = ncrpca(train, min(rank_init, ttrain - 1));
        mu = mean(Linit, 2);
        [Ut, ~, ~] = svd(1 / sqrt(ttrain) * (Linit - repmat(mu, 1, ttrain)), 'econ');
        P = Ut(:, 1:min(rank_init, size(Ut, 2))); r = size(P, 2);
        P_old = P; k = 0; ph = 0;
        Lbuf = zeros(d, alpha); Lprev = zeros(d, 1);
        opts.tol = 1e-3; opts.print = 0;
        for i = ttrain + 1:last
            m1 = readf(i);
            t0 = tic;
            mvec = m1 - mu;
            Atf.times = @(z) z - (P * (P' * z));
            Atf.trans = Atf.times;
            y = Atf.times(mvec);
            opts.delta = norm(Atf.times(Lprev));
            xcs = yall1(Atf, y, opts);
            omega = sqrt(mvec' * mvec / d);
            T = find(abs(xcs) > omega);
            s = zeros(d, 1);
            if ~isempty(T)
                PT = P(T, :);
                if isfield(params, 'cgls_operator') && params.cgls_operator
                    % J12: the same CGLS on phiT given as an operator. The authors' cgls accepts a
                    % function handle and then starts from x = 0, r = y, s = phiT' y with the same
                    % default iteration limit min(d, |T|, 20): the iterates are those of the dense
                    % call in exact arithmetic. Memory and time per product drop from O(d |T|) to
                    % O(d r), which is what makes 80 000 cells affordable.
                    s(T) = cgls(@(z, mode) phiT_apply(z, mode, P, PT, T), y, 0, 1e-3);
                else
                    phiT = -P * PT';                      % columns T of (I - P P')
                    phiT(sub2ind(size(phiT), T', 1:numel(T))) = phiT(sub2ind(size(phiT), T', 1:numel(T))) + 1;
                    s(T) = cgls(phiT, y, 0, 1e-3);
                end
            end
            l = mvec - s;
            Lprev = l;
            j = i - ttrain;                               % NORST_real's column index ii = j + 1
            Lbuf(:, mod(j - 1, alpha) + 1) = l;
            if j > alpha && ~mod(j - 1, alpha)            % NORST_real: ~mod(ii - 1, alpha), ii = j
                if ~ph
                    MM = (1 / sqrt(alpha)) * (Lbuf - P_old * (P_old' * Lbuf));
                    if svds(MM, 1) >= sqrt(ev_thresh), ph = 1; k = 0; end
                else
                    P = simpleEVD(Lbuf, r);
                    k = k + 1;
                    if k == K + 1, P_old = P; k = 1; ph = 0; end
                end
            end
            native = false(d, 1); native(T) = true;
            % NORST's background equals the frame off the support, so x - background is s and the
            % common rule would just copy T. The comparable residual is the frame minus its
            % projection on the tracked subspace - what NORST itself hands to its l1 solver.
            dt = toc(t0);
            if i >= first
                times(i - first + 1) = dt;
                write_masks(native, common_rule(y, kappa), i, outN, outC, f, h, w, H, W);
            end
        end
    case 'incpcp'
        lambda = params.lambda; iL = 2; bL = 150;
        x = readf(1) / 255;                           % k0 = 1: thin QR of the first frame, V = I_1
        S = norm(x); U = x / max(S, eps); V = 1; m = 1;
        if first == 1                                 % never happens on CDnet (ROI starts later)
            error('incpcp: temporal ROI starts at frame 1');
        end
        for k = 2:last
            x = readf(k) / 255;
            t0 = tic;
            m = m + 1;
            [U, S, V] = inc_svd(x, U, S, V);          % line 2
            for j = 1:iL
                l = U * S * V(end, :)';               % line 3
                s = shrink(x - l, lambda);            % line 4
                if j == iL, break; end                % line 5
                [U, S, V] = rep_svd(x - s, U, S, V);  % line 6
            end
            if m >= bL, [U, S, V] = dwn_svd_first(U, S, V); end   % line 7
            native = unimodal_mask(abs(s));
            dt = toc(t0);
            if k >= first
                times(k - first + 1) = dt;
                write_masks(native, common_rule(x - l, kappa), k, outN, outC, f, h, w, H, W);
            end
        end
    otherwise
        error('unknown method %s', method);
end
fid = fopen(fullfile(outT, [category '_' video '.txt']), 'w');
fprintf(fid, '%.6f\n', times);
fclose(fid);
end

function L = update_col_orpca(L, A, B, lambda1)
% STOC-RPCA's update_col (a subfunction there, so reproduced verbatim).
[~, ncol] = size(L);
A = A + lambda1 * eye(ncol, ncol);
for j = 1:ncol
    bj = B(:, j); lj = L(:, j); aj = A(:, j);
    temp = (bj - L * aj) / A(j, j) + lj;
    L(:, j) = temp / max(norm(temp), 1);
end
end

function [U1, S1, V1] = inc_svd(d, U0, S0, V0)
% Rodriguez & Wohlberg 2016, Sec. 4.1, eqs. (16)-(23): thin SVD of [D d], non-increasing rank.
r = size(S0, 1);
x = U0' * d; zx = d - U0 * x; rx = norm(zx); p = zx / max(rx, eps);
K = [S0, x; zeros(1, r), rx];
[G, Sh, Hm] = svd(K);
U1 = U0 * G(1:r, 1:r) + p * G(r + 1, 1:r);
S1 = Sh(1:r, 1:r);
V1 = [V0 * Hm(1:r, 1:r); Hm(r + 1, 1:r)];
end

function [U1, S1, V1] = rep_svd(dhat, U0, S0, V0)
% Sec. 4.3, eqs. (31)-(36): replace the last column of [D d] = U0 S0 V0' by dhat.
r = size(S0, 1); n = size(V0, 1);
y = V0(end, :)'; e = zeros(n, 1); e(end) = 1;
zy = e - V0 * y; ry = sqrt(max(1 - y' * y, 0)); q = zy / max(ry, eps);
x = U0' * dhat - S0 * y; zx = dhat - U0 * (U0' * dhat); rx = norm(zx); p = zx / max(rx, eps);
K = [S0 + x * y', ry * x; rx * y', rx * ry];
[G, Sh, Hm] = svd(K);
U1 = U0 * G(1:r, 1:r) + p * G(r + 1, 1:r);
S1 = Sh(1:r, 1:r);
V1 = V0 * Hm(1:r, 1:r) + q * Hm(r + 1, 1:r);
end

function [U1, S1, V1] = dwn_svd_first(U0, S0, V0)
% Sec. 4.2, eqs. (24)-(30), for the first (oldest) column: zero it, then drop its row of V.
r = size(S0, 1); n = size(V0, 1);
y = V0(1, :)'; e = zeros(n, 1); e(1) = 1;
zy = e - V0 * y; ry = sqrt(max(1 - y' * y, 0)); q = zy / max(ry, eps);
K = [S0 - S0 * (y * y'), -ry * (S0 * y); zeros(1, r), 0];
[G, Sh, Hm] = svd(K);
U1 = U0 * G(1:r, 1:r);
S1 = Sh(1:r, 1:r);
V1 = V0 * Hm(1:r, 1:r) + q * Hm(r + 1, 1:r);
V1 = V1(2:end, :);
end

function selftest_incpcp()
% The rank-1 operations are exact when the represented matrix has exact rank r (J03 amd. 3).
rng(1); m = 60; n = 9;
for r = [1 3]
    A = randn(m, r) * randn(r, n);
    [U, S, V] = svd(A, 'econ'); U = U(:, 1:r); S = S(1:r, 1:r); V = V(:, 1:r);
    best = @(B) truncate(B, r);
    d = randn(m, 1);
    [U1, S1, V1] = inc_svd(d, U, S, V);
    B = [A d]; e1 = norm(U1 * S1 * V1' - best(B)) / norm(best(B));
    [U2, S2, V2] = rep_svd(d, U, S, V);
    B = [A(:, 1:end - 1) d]; e2 = norm(U2 * S2 * V2' - best(B)) / norm(best(B));
    [U3, S3, V3] = dwn_svd_first(U, S, V);
    B = A(:, 2:end); e3 = norm(U3 * S3 * V3' - B) / norm(B);
    o = max([norm(U1' * U1 - eye(r)), norm(V1' * V1 - eye(r)), norm(U2' * U2 - eye(r)), ...
             norm(V2' * V2 - eye(r)), norm(U3' * U3 - eye(r)), norm(V3' * V3 - eye(r))]);
    fprintf('r=%d  incSVD %.2e  repSVD %.2e  dwnSVD %.2e  orthonormality %.2e\n', r, e1, e2, e3, o);
    assert(max([e1 e2 e3 o]) < 1e-10, 'incpcp rank-1 operations are not exact');
end
fprintf('selftest_incpcp passed\n');
end

function T = truncate(B, r)
[U, S, V] = svd(B, 'econ');
T = U(:, 1:r) * S(1:r, 1:r) * V(:, 1:r)';
end

function s = shrink(v, lambda)
s = sign(v) .* max(abs(v) - lambda, 0);
end

function out = phiT_apply(z, mode, P, PT, T)
% Columns T of (I - P P') as an operator, in the calling convention of the authors' cgls:
% mode 1 returns phiT * z (z of length |T|), mode 2 returns phiT' * z (z of length d).
if mode == 1
    out = -(P * (PT' * z));
    out(T) = out(T) + z;
else
    out = z(T) - PT * (P' * z);
end
end

function m = unimodal_mask(a)
% Rosin (2001) unimodal threshold: line from the histogram peak to the last non-empty bin;
% the threshold is the bin edge farthest from that line (256 bins on [0, max a]).
m = false(size(a));
top = max(a);
if top <= 0, return; end
edges = linspace(0, top, 257);
c = histcounts(a, edges)';
[cp, ip] = max(c);
il = find(c > 0, 1, 'last');
if il <= ip + 1, m = a > edges(il); return; end
i = (ip:il)';
dist = abs((c(il) - cp) * (i - ip) - (il - ip) * (c(i) - cp)) / hypot(c(il) - cp, il - ip);
[~, k] = max(dist);
m = a > edges(i(k) + 1);
end

function m = common_rule(e, kappa)
sigma = 1.482602218505602 * median(abs(e - median(e)));
m = abs(e) > kappa * max(sigma, eps);
end

function x = grid_frame(path, f, h, w)
im = imread(path);
if size(im, 3) > 1, im = rgb2gray(im); end
im = double(im(1:h * f, 1:w * f));
x = reshape(squeeze(mean(mean(reshape(im, f, h, f, w), 1), 3)), [], 1);
end

function write_masks(native, common, i, outN, outC, f, h, w, H, W)
imwrite(upsample(native, f, h, w, H, W), fullfile(outN, sprintf('bin%06d.png', i)));
if ~isempty(outC)
    imwrite(upsample(common, f, h, w, H, W), fullfile(outC, sprintf('bin%06d.png', i)));
end
end

function out = upsample(m, f, h, w, H, W)
g = reshape(m, h, w);
up = kron(g, true(f));
out = false(H, W);
out(1:h * f, 1:w * f) = up;
if h * f < H, out(h * f + 1:end, 1:w * f) = repmat(up(end, :), H - h * f, 1); end
if w * f < W, out(:, w * f + 1:end) = repmat(out(:, w * f), 1, W - w * f); end
out = uint8(out) * 255;
end

function roi = load_roi(videoDir)
fid = fopen(fullfile(videoDir, 'temporalROI.txt'));
roi = fscanf(fid, '%d');
fclose(fid);
end

function mkdir_quiet(p)
if ~isempty(p) && ~exist(p, 'dir'), mkdir(p); end
end
