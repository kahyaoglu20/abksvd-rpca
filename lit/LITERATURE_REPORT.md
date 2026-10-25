# Literature report: tracker-in-the-loop robust subspace tracking

*Prepared 2026-10-23/24 by the literature researcher. Companion file:
`refs_verified.bib` (verified entries with DOI or arXiv id only). Planning files of the
handed-over package named below (`06_LITERATURE_MAP.md`, `LITERATURE_NOTES.md`) were inputs to
this report; everything they contributed is merged here, and they are not part of this
repository.*

**How things were verified.** Bibliographic fields were checked against
(i) the DOI registry record (Crossref API, i.e. publisher-deposited
metadata), (ii) the arXiv API or arXiv PDF, (iii) publisher landing pages
(PMLR, Springer, changedetection.net) or (iv) author-hosted PDFs. Quotes are
verbatim from the PDF named next to them. Page numbers are **PDF page
numbers of the version read** (arXiv or author PDF) unless marked as journal
pages. Where only an abstract on a publisher page could be read, this is
stated. Nothing is completed from memory; a "not found" or "not verified"
means exactly that.

Short source codes used below:

| Code | Document actually read |
|---|---|
| [NORST-arx] | arXiv:1712.06061v4 (6 Jul 2018), Narayanamurthy & Vaswani, "Nearly Optimal Robust Subspace Tracking" — long version of the ICML 2018 paper (PMLR 80:3701–3709) |
| [NORST-JSAIT] | arXiv:2006.08030v3, "Fast Robust Subspace Tracking via PCA in Sparse Data-Dependent Noise" — the archival journal version of NORST, IEEE JSAIT 1(3):723–744, 2020, doi:10.1109/JSAIT.2020.3040365 |
| [sReProCS-TIT] | arXiv:1705.08948v4 = IEEE TIT 65(3):1547–1577, 2019, doi:10.1109/TIT.2018.2872023, "Provable Dynamic Robust PCA or Robust Subspace Tracking" (analyses **simple-ReProCS**, not NORST) |
| [NORST-miss] | arXiv:1810.03051v2 = IEEE TSP 67(16):4245–4260, 2019, doi:10.1109/TSP.2019.2924595 |
| [ReProCS-TIT14] | arXiv:1211.3754v10 = IEEE TIT 60(8):5007–5039, 2014, doi:10.1109/TIT.2014.2331344 |
| [SPM18] | arXiv:1711.09492v4 = IEEE SPM 35(4):32–55, 2018, doi:10.1109/MSP.2018.2826566 |
| [PIEEE18] | arXiv:1803.00651v2 = Proc. IEEE 106(8):1359–1379, 2018, doi:10.1109/JPROC.2018.2844126 |
| [pROST] | arXiv:1302.2073v2 (preprint of MVA 25(5):1227–1240, 2014, doi:10.1007/s00138-013-0555-4) |
| [GRASTA-arx] | arXiv:1109.3827v2, He, Balzano, Lui, "Online Robust Subspace Tracking from Partial Information" |
| [SG99] | Stauffer & Grimson CVPR 1999 author PDF (www.ai.mit.edu/projects/vsam/Publications/stauffer_cvpr98_track.pdf); proceedings pp. 246–252 |
| [ZvdH06] | Zivkovic & van der Heijden, PRL 27(7):773–780, 2006 — author "article in press" PDF via Wayback copy of zoranz.net |
| [Taycher05] | Taycher, Fisher, Darrell, WACV/MOTION 2005 author PDF (people.csail.mit.edu/fisher/publications/papers/taycher05motion.pdf) |
| [Sakbot03] | Cucchiara et al. TPAMI 2003, author PDF (aimagelab-legacy.ing.unimore.it/imagelab/pubblicazioni/pami_sakbot.pdf) |
| [CDnet14] | Wang et al., CDnet 2014, CVF open-access PDF (CVPRW 2014) |
| [Bouwmans17-arx] | arXiv:1511.01245v3 (preprint of Computer Science Review 23:1–71, 2017) |

---

## 1. Summary, novelty statement, confidence

**What the literature already has.**
- *Provable RST excludes long stops by assumption.* NORST, s-ReProCS and
  NORST-miss require every pixel to be an outlier (or missing) in at most
  0.01/f² (0.001/f² for missing) of each α-frame window; a target that stays
  longer than ≈ b0α = 0.01·C r log n frames violates this, and none of these
  papers says what happens then (Q1).
- *Absorption-time formulas exist only for per-pixel mixtures*: "the object
  should be static for approximately log(1 − cf)/log(1 − α) frames"
  (Zivkovic & van der Heijden 2006). Stauffer & Grimson give only "1/α
  defines the time constant". Nothing comparable was found for GRASTA,
  OR-PCA, ReProCS/NORST, incPCP, pROST, PAST-type or Brand-iSVD trackers (Q2).
- *The mechanism behind fact (a) is known in subspace tracking*: PAST and
  PETRELS write forgetting subspace tracking as exponentially weighted RLS,
  PETRELS explicitly "for each row of the subspace matrix in parallel", with
  masks (Q2, Q7). Its use to derive absorption dynamics was not found.
- *Tracker / high-level feedback into background maintenance is established
  for per-pixel models* (Harville 2002; Sakbot 2003; Taycher et al. 2005, the
  latter with the tracker's predictive distribution gating the update), and
  *detection-gated low-rank updates exist heuristically* (Chen et al. 2016:
  "suspend the background updating for those regions where the detected
  moving object comes to standstill") (Q3).
- *Lock-in is named but not bounded*: Sakbot's "deadlock" (Q3).
- *Floating-point drift of Brand's iSVD has just been analysed* (Zhang,
  arXiv 2204.05398v3, May 2026) — for unmasked, non-forgetting streams in
  double precision (Q6).
- *EWMA Marchenko–Pastur analogue exists* (Pafka–Potters–Kondor 2004; Potters
  et al. 2005: edges solve λ± = log λ± + q + 1), and BBP-type thresholds for
  arbitrary invariant noise laws exist (Benaych-Georges & Nadakuditi 2011);
  their combination for EWMA covariances was not found stated (Q5).

**Proposed novelty statement (three sentences).**
1. For forgetting-based robust subspace trackers we give, to our knowledge,
   the first quantitative analysis of how a stationary target is absorbed:
   using the known row-wise RLS form of exponentially weighted subspace
   tracking (PAST/PETRELS), the fit on each target pixel climbs with the
   leverage of the current frame independently of target size, and a
   size-dependent rank-crossing cascade follows when the accumulated leak
   crosses an EWMA Marchenko–Pastur edge — whereas prior absorption-time rules
   concern per-pixel mixture models only and the provable robust-subspace-
   tracking guarantees exclude stops longer than a small fraction of their
   update window.
2. We formalise why no causal frame-only estimator can both retain stopped
   targets and adapt to permanent changes (a conflict stated only
   qualitatively before, e.g. for pROST), and resolve it with object-level
   history by feeding a Kalman tracker's predictive density back as masks or
   weights into the subspace update, with accuracy and drift-bias bounds for
   the masked least-squares step — tracker feedback has so far been proposed
   for per-pixel background models and detection-gated low-rank updates only
   heuristically, and existing missing-data guarantees (NORST-miss) exclude
   long, data-dependent masks.
3. We bound the persistence of errors locked in by such a closed loop under
   protection policies with expiry and a noisy verifier, a failure mode
   previously only described (Sakbot's "deadlock"), and we analyse the float32
   behaviour of the masked, forgetting Brand iSVD that implements it, a
   regime outside the recent floating-point analysis of incremental SVD.

**Confidence.** Overall *medium*. Per claim: C1 *medium-high* for the
absorption analysis itself, *low* for the per-pixel RLS identity as such
(must be presented as known, citing PAST/PETRELS); C2 *medium* (the
impossibility argument is elementary; the quantile horizon was not found
anywhere); C3 *medium* (masked LS bounds are close to textbook; the novelty is
the regime: long, tracker-driven masks with forgetting); C4 *low-medium*
(Taycher et al. 2005 already gate a background update with a tracker's
predictive distribution; our novelty is the subspace setting and the
leakage/conditioning analysis of the Mahalanobis margin); C5 *medium*; C6
*low-medium* after Zhang 2026; C7 is empirical (no novelty claim; official
baselines in §4).

**What could falsify it.** (i) A paper analysing time-to-absorption of a
stationary object for GRASTA/ReProCS/incPCP/PAST/iSVD-type trackers — the
most likely places are papers citing pROST, NORST or Zivkovic & van der
Heijden 2006 (citation indices were not available to me); (ii) an older
eigenbackground paper with tracker-masked incremental PCA updates (Oliver et
al. 2000; Rymel et al. 2004; Li 2004; Skočaj & Leonardis 2003 — located but
not read); (iii) the full text of Harville 2002 turning out to use tracker
state, not only depth-based modules, for feedback (weakens C4 further);
(iv) a follow-up to Zhang 2026 covering forgetting or masks (C6); (v) a
radar/sonar clutter-map or STAP paper that censors tracked targets from a
recursively updated low-rank clutter subspace with an analysis of target
self-cancellation (not searched systematically).

**Accessed vs not accessed.** Read on primary pages: all arXiv papers listed in
the header; author PDFs of Stauffer–Grimson, Zivkovic–van der Heijden (2006),
Sakbot, Taycher et al., Chen et al. 2016; CDnet 2014 paper (CVF); the official
CDnet results and method pages; PMLR, NeurIPS and Springer landing pages;
Crossref records for every DOI cited. **Not accessible / not read:** full
texts of Harville 2002 (abstract only), Porikli et al. 2008 (abstract only),
Brand 2002 and 2006 (only the MERL cover pages with abstracts), PAST 1995
(bibliographic record only; content via the 2018 survey), Zivkovic ICPR 2004,
gs-incPCP 2016, COROLA beyond §2.1.1, the eigenbackground papers, Haykin,
Ljung & Söderström, Stewart & Sun, Blackman & Popoli. Google Scholar
"cited by" lists were not available, so forward-citation coverage is
incomplete.

---

## 2. Answers to Q1–Q7

### Q1. NORST / NORST-miss: exact assumptions on outlier and missing supports; why a long stop violates them; what ReProCS papers say about slow/static foreground

**Definition (identical in substance in all NORST-family papers).**
[NORST-arx] §2.2, p. 5:

> "We define max-outlier-frac-rowα as the maximum fraction of outliers
> (nonzeros) per row of any sub-matrix of X with α consecutive columns. To
> understand this precisely, for a time interval, J, define
> γ(J) := max_{i=1,2,...,n} (1/|J|) Σ_{t∈J} 1{i∈Tt} where 1S is the indicator
> function for statement S. [...] Let J^α denote a time interval of duration
> α. Then max-outlier-frac-rowα := max_{J^α⊆[1,d]} γ(J^α)."

(The formula is reproduced from the text layer of the PDF; symbols as in the paper.)

**The bound in the main theorem.** [NORST-arx] Theorem 2.2, p. 5:

> "Let α := Cf²r log n, Λ := E[a1a1′], λ+ := λmax(Λ), λ− := λmin(Λ),
> f := λ+/λ− [...] If [...] 3. max-outlier-frac-col ≤ c1/µr,
> max-outlier-frac-rowα ≤ b0 := c2/f²;"

and the constants are fixed in Definition 4.6, p. 14:

> "1. the constants used in Theorem 2.2: c1 = 0.01, c2 = 0.01 [...]
> 4. bound on max-outlier-frac-rowα: b0 := 0.01/f²."

The archival NORST version states the same as an assumption.
[NORST-JSAIT] Assumption 3.8, p. 6:

> "Assumption 3.8 (Outliers are spread out). Let max-outlier-frac-col :=
> maxt |Tt|/n; let max-outlier-frac-row(α) be the maximum fraction of
> nonzeros per row of any sub-matrix of X[ttrain,d] with α consecutive
> columns, and let max-outlier-frac-row_init be the maximum fraction of
> outliers per row of any sub-matrix of X[1,ttrain]. Assume that
> max-outlier-frac-col ≤ c1/µr, max-outlier-frac-row(α) ≤ c2/f², and
> max-outlier-frac-row_init ≤ c3/r."

The reason for it, in the authors' words ([NORST-JSAIT] §III, p. 6):

> "(vi) the outlier support Tt changes enough over time so that there is at
> least one outlier-free observation of each scalar entry of ℓt in each
> mini-batch of yt's. [...] (vi) can be ensured by bounding the maximum
> fraction of outliers in any row of any α-mini-batch sub-matrix of X."

and the identifiability argument that a static support makes the outlier
matrix low-rank ([NORST-JSAIT] footnote 6, p. 8):

> "Let b0 = max-outlier-frac-row and suppose b0 is a constant [...]. Let the
> support and nonzero entries of XJ be constant for the first b0α columns;
> after this, move the nonzero entries down in such a way that there is no
> overlap of supports; and repeat this every b0α columns. With this, the
> max-outlier-frac-row = b0 and the rank of XJ is α/(b0α) = 1/b0 since there
> are only 1/b0 unique vectors in this matrix construction."

**simple-ReProCS (the TIT 2019 paper).** [sReProCS-TIT] Theorem 2.2, p. 6,
item 3b: "max-outlier-frac-rowα ≤ ρrow := 0.01/f²", with "α ≥ α∗ :=
Cf²(r log n)" (eq. 9, p. 6). The authors add (p. 9) that the f-dependence is
needed only during the SVD re-estimation interval: "for all time instants
except the α-length period when the subspace re-estimation (for deletion)
step is run, we only need max-outlier-frac-rowα ≤ 0.01."

**NORST-miss (missing entries).** [NORST-miss] Definition 1.3, p. 3:

> "For a discrete time interval, J, let γ(J) := max_{i=1,2,...,n} (1/|J|)
> Σ_{t∈J} 1{i∈Tt} [...] So, γ(J) is the maximum fraction of missing entries
> in any row of LJ. Let J^α denote a time interval of duration α. Then,
> max-miss-frac-rowα := max_{J^α⊆[1,d]} γ(J^α). Also, max-miss-frac-col :=
> maxt |Tt|/n."

Theorem 2.4 (noise-free), p. 4: "2) max-miss-frac-col ≤ c1/µr,
max-miss-frac-rowα ≤ c2/f²; [...] 4) at's are independent of the set of
missing entries Tt;" — the summary table on p. 6 lists the constants as
"max-miss-frac-rowα ≤ 0.001/f²" and "max-miss-frac-col ≤ 0.01/µr". The
authors explicitly motivate the deterministic (non-Bernoulli) model by video
occlusions (p. 5): "video occlusions by foreground objects are often slow
moving or occasionally static, rather than being totally random. Our
guarantee does not require the Bernoulli model but the tradeoff is that, in
general, it needs more observed entries."

**Why a target that stays longer than the window violates the assumptions
(our derivation, from the quoted definitions).** If a target covers pixel i
continuously for s frames, then for any window J^α contained in the stop,
γ(J^α) = 1, and for a window that overlaps it, γ ≥ min(s, α)/α. The
assumption therefore fails as soon as min(s, α)/α > b0, i.e. as soon as
s > b0 α. With the paper's constants, b0 α = (0.01/f²)(C f² r log n) =
0.01 C r log n frames: **the tolerated stop length is O(r log n) frames,
independent of f, and any stop longer than α frames gives γ = 1, the
maximum possible violation** (100 times the NORST bound when f = 1). The
same arithmetic holds for NORST-miss with 0.001 in place of 0.01, i.e. a
masked (missing) target may occupy a pixel for at most 0.001·C r log n frames
per window. Two consequences for us: (1) protection masks that hold a pixel
missing for the whole stop are *outside* the NORST-miss guarantee for any
stop longer than a small fraction of α; (2) NORST-miss additionally assumes
the missing set is independent of the subspace coefficients (item 4), which
tracker masks driven by residuals need not satisfy. Neither paper analyses
what happens when the condition fails (no absorption statement).

**What the ReProCS papers say about slow/static foreground.**
- [NORST-arx] §1, p. 4: "For the video application, this implies that NORST
  tolerates slow moving and occasionally static foreground objects much
  better than all other approaches."
- [sReProCS-TIT] footnote 4, p. 6: "One practical application where this is
  useful is for slow moving or occasionally static video foreground moving
  objects. For a stylized example of this, see Model 6.19 given in Sec. VI."
  Model 6.19 (p. 19) is a 1-D object that "is static for β frames at a time
  and then moves down", with β = c0τ; the authors note that then
  "max-outlier-frac-rowα is still bounded by 2c0" (p. 19) — i.e. stops are
  allowed only as a bounded fraction of each window.
- [ReProCS-TIT14] abstract, p. 1: "In simulation experiments, we observe that
  the last assumption holds as long as there is some support change of St
  every few frames." and p. 10: "Even one index change every 50 frames was
  enough to ensure that the errors decayed down to small enough values,
  although in this case dt was large at certain times".
- [SPM18] p. 7: "The looser requirement on outlier fractions per row means
  that ReProCS can tolerate slow moving or occasionally static objects better
  than other approaches (does not confuse these for the background)." and
  p. 18 on CDnet IOM: "In these sequences, the moving foreground objects were
  motionless most of the time. This is a setting of large outlier fractions
  per row. As explained earlier, all static robust PCA methods that do not
  exploit slow subspace change will fail for this setting."
- [PIEEE18] p. 11: "For the video application, this means that it allows
  large-sized and/or slow-moving or occasionally static foreground objects
  much better than all other approaches."

**Bottom line for Q1.** The NORST family tolerates stops only up to a
constant fraction (≤ 0.01/f², or 0.001/f² for missing entries) of every
α-window; a stationary target held longer than ≈ b0 α frames is outside every
published guarantee, and none of these papers states what the algorithm does
then. "Occasionally static" in their text means "static for a bounded
fraction of each window".

---

### Q3. Feedback from tracking / high-level modules into background maintenance

**Short answer.** Yes — for *per-pixel* models, high-level and tracker
feedback into background maintenance is old (Harville 2002; Sakbot 2003;
Taycher–Fisher–Darrell 2005, which explicitly couples a Kalman-type object
tracker with the background filter). For *low-rank / subspace* models I found
one method whose low-rank background update is gated by previously detected
(salient) motion to keep stopped objects out (SMD-RPCA, Chen et al. 2016,
batch-wise RPCA), several self-masked online low-rank updates (DECOLOR-style
COROLA; pROST's pixel weights), and the row-wise masked RLS of PETRELS — but
**no paper that feeds a tracker's (Kalman) predictive state back as masks or
weights into an online subspace/iSVD update, and none with guarantees on
accuracy or error persistence of such a loop**. Searches: Google-type web
search (several query families: "tracking feedback" + background
maintenance / robust PCA / subspace; "selective update" + low-rank;
"stationary/stopped" + online RPCA), backward references of Taycher 2005 and
Bouwmans et al. 2017 (Table 14 "intermittent motion" and "ghost
suppression" lists), and the CDnet method lists. Not searched: Google
Scholar "cited by" lists (not accessible to me), patents beyond what the
web search returned.

**Per-pixel models with high-level feedback (verified).**

1. *Harville, ECCV 2002* (LNCS 2352, pp. 543–560, doi:10.1007/3-540-47977-5_36;
   Springer page checked; full text **not accessible** to me, so only the
   abstract was read). The abstract says TAPP-MOG methods have difficulty
   adapting to uninteresting changes "without compromising foreground
   segmentation" of objects "such as people, where they occlude the background
   for too long", and proposes that high-level modules "can use pixel-wise maps
   of positive and negative feedback"; the demonstration uses "high-level
   modules that all rely on dense depth data from a stereo camera" (short
   quotes from the Springer abstract page). Per-pixel MoG, heuristic, no
   analysis.
2. *Cucchiara, Grana, Piccardi, Prati, TPAMI 2003 (Sakbot)* ([Sakbot03],
   author PDF). Abstract, p. 1: "This work proposes a general-purpose method
   which combines statistical assumptions with the object-level knowledge of
   moving objects, apparent objects (ghosts) and shadows acquired in the
   processing of the previous frames. Pixels belonging to moving objects,
   ghosts and shadows are processed differently in order to supply an
   object-based selective update." Section II, p. 6 — the clearest
   pre-existing statement of a **lock-in / closed-loop persistence failure**:
   > "Foreground points resulting from the background subtraction could be
   > used for the selective background update; nevertheless, in this case, all
   > the errors made during background subtraction will consequently affect the
   > selective background update. A particularly critical situation occurs
   > whenever moving objects are stopped for a long time and become part of the
   > background. When these objects start again, a ghost is detected in the
   > area where they were stopped. This will persist for all the following
   > frames, preventing the area to be updated in the background image
   > forever, causing deadlock [10]."

   Their remedy is object-level classification by average optical flow (MVO
   vs ghost): "MVOs should have significant motion, while ghosts should have a
   near-to-zero average optical flow since their motion is only apparent"
   (p. 6–7). Note that this rule classifies a *stopped real object* like a
   ghost (zero flow), i.e. Sakbot resolves the stop-then-leave / ghost
   ambiguity in favour of fast adaptation — exactly the trade-off of C2.
3. *Taycher, Fisher, Darrell, WACV/MOTION 2005* ([Taycher05], author PDF;
   pp. 120–125, doi:10.1109/ACVMOT.2005.63). Abstract, p. 1: "Unfortunately
   these models also tend to adapt to foreground objects that become
   stationary for a period of time; as a result such objects are no longer
   considered for further processing. In this paper, we propose the first (to
   our knowledge) statistically consistent method for incorporating feedback
   from high-level motion model to modify adaptation behavior." §3, p. 3:
   > "That is, the background model should not be adapted to pixels that the
   > tracking system predicts to be generated by the foreground objects, and
   > visa versa, pixels that are predicted to belong to background should not
   > be considered by the tracker."

   The update uses the tracker's *predictive* distribution (message
   µ_{T^{t−1}→T^t}) to label pixels before the background update (§3.1,
   step 3: "Update the background model using foreground labels predicted by
   the object tracker"). Implementation, §4, p. 4: "The background
   distribution was modeled with a single (per-pixel) Gaussian with fixed
   variance and variable mean" and "an object (blob) tracker with first-order
   linear dynamics". Result (Fig. 2 caption, p. 4): in the stand-alone
   system a vehicle "remained stationary from frame 690 to the end of the
   sequence, and was incorporated into the background model at frame 719";
   with feedback the class-2 (missed vehicle) errors went from 2861 to 0. They
   note the background model "is usually" per-pixel but "this is not assumed"
   (§3, p. 2). No analysis of absorption time, of accuracy under masks, or of
   lock-in. Journal follow-up: Taycher, Fisher, Darrell, CVIU 108(3):243–260,
   2007 (doi:10.1016/j.cviu.2006.11.022), abstract: "adaptive background
   models adapt to foreground objects that become stationary—and constraints
   from the global model can make them more robust."
4. *Porikli, Ivanov, Haga, EURASIP JASP 2008, art. 197875* (Springer landing
   page abstract only). Dual long-/short-term per-pixel Gaussian backgrounds,
   "adapted online using a Bayesian update mechanism imposed at different
   learning rates"; positioned explicitly *against* "tracking-based approaches
   that heavily depend on accurate detection of moving objects". No time law
   on the abstract page.
5. Further per-pixel feedback work (bibliography verified, content not read
   beyond titles): Cheung & Kamath, "Robust background subtraction with
   foreground validation for urban traffic video", EURASIP JASP 2005
   (doi:10.1155/ASP.2005.2330); Hofmann et al., PBAS, "Background
   segmentation with feedback", CVPRW 2012 (pixel-level parameter feedback,
   not tracker feedback); Heras Evangelio & Sikora, dual background + FSM,
   EURASIP JIVP 2011; Lin et al., back-tracing verification, IEEE TIFS 2015
   (a *verifier* for static objects — relevant to C5); Koller et al. ICPR 1994
   (early selective update).

**Low-rank / subspace models (verified).**

6. *Chen, Li, Qin, Hao, Pattern Recognition 52:410–432, 2016 ("SMD-RPCA")*
   (author PDF, §7.1, p. 10):
   > "the IOM problem can be practically solved with the help of the
   > following two strategies: (1) we should suspend the background updating
   > for those regions where the detected moving object comes to standstill by
   > making the static object keep a high saliency value; and (2) as for the
   > newly-exposed background areas that are previously covered by the
   > "current static object", their updating should be further boosted."

   and "we resort to employing the saliency-degree analysis over the
   previously detected salient motion to guide the updating of current
   low-rank information" (same page). This is the closest *subspace-side*
   precedent for C3/C4: detection history gates the low-rank update to keep
   stopped objects out and to heal ghosts. Differences: batch RPCA on
   frame-batches (BRP low-rank analysis), saliency (appearance contrast) rather
   than a tracker state, heuristic, no analysis. Bouwmans et al. 2017
   ([Bouwmans17-arx], PDF p. 40) summarise it as "the background maintenance is
   suspended for those regions where the detected moving objects come to
   standstill".
7. *Rodríguez & Wohlberg, GlobalSIP 2016, pp. 197–201* ("gs-incPCP"; full text
   not read; content from [Bouwmans17-arx] PDF p. 40): "suppress the ghost by
   using two simultaneous background estimates based on observations over the
   previous N1 and N2 frames with N1 ≪ N2" — the dual-rate idea of Porikli et
   al. transplanted to incremental PCP; frame-only (no tracker).
8. *pROST* ([pROST] §3.3, p. 5): per-pixel weights from the model's own
   residual, wi = 1 if |xi − ui⊤y| < δ, ω otherwise, and "In order to be able
   to slowly incorporate foreground objects into the background, ω should be
   set to a small, but non-zero value." §5.2, pp. 8–9, gives the clearest
   statement of the C2 conflict for a subspace tracker:
   > "When an object starts to move that was formerly a part of the
   > background, the newly revealed background, which will now be labeled as
   > foreground, has to be integrated into the model as quickly as possible. At
   > the same time, the moving object has to remain in the foreground, even when
   > it stops moving and becomes stationary. When a foreground object becomes
   > stationary it has the same spatio-temporal properties as the newly
   > revealed background, and consequently our algorithm will treat them
   > equally. The demands are therefore conflicting. [...] through the
   > individual weighting coefficients included in the cost function, pROST
   > could solve this problem in principle."

   Self-weights only; no tracker; no analysis.
9. *COROLA* (Shakeri & Zhang, CVIU 146:27–39, 2016; arXiv:1505.03566 read):
   online, DECOLOR-type masked loss "PS⊥(D − L)" in which "S⊥ is the
   complement of S and its elements are 1 for background pixels" (§2.1.1,
   p. 7) — i.e. masked least-squares background update from the model's *own*
   detections.
10. *PETRELS* (Chi, Eldar, Calderbank, IEEE TSP 61(23):5947–5959, 2013;
    arXiv:1207.6353v2 read): "Subspace identification is perfermed [sic] via a
    recursive procedure for each row of the subspace matrix in parallel with
    discounting for previous observations" (abstract, p. 1). With the
    observation mask Ω_n(i) in each row's RLS (Balzano–Chi–Lu 2018 survey,
    Alg. 6, p. 13) this is formally a *masked, forgetting, row-wise RLS
    subspace tracker* — the generic machinery our masked update instantiates,
    with masks treated as missing-at-random data, not as tracker beliefs.
11. *NORST-miss* (Q1): the closest *theory* for masked updates; its
    assumptions exclude long stops (max-miss-frac-rowα ≤ 0.001/f²) and require
    masks independent of the coefficients.

**Closest five overall** (detailed comparison in §3): Taycher et al. 2005;
Harville 2002; Chen et al. 2016 (SMD-RPCA); Cucchiara et al. 2003 (Sakbot);
Narayanamurthy–Vaswani NORST/NORST-miss (2018–2020). Runners-up: pROST
(2014), PETRELS (2013), Zivkovic & van der Heijden (2006), Rodríguez &
Wohlberg gs-incPCP (2016), Porikli et al. (2008).

**Coordinator's fact (b) — ghost protection that never expires because
centroid jitter resets the stillness clock.** Not found. The closest
published description of the *phenomenon* (a protection/selective-update
loop that never releases a ghost) is Sakbot's "deadlock" quoted above,
caused there by pixel-level selective update, not by jitter. Stationarity
tests in the static-object literature that I could read (Porikli et al.
abstract; Sakbot's average-optical-flow test) do not discuss jitter of a
track centroid. I did not find a paper that measures stillness by
displacement from an anchor position to avoid this; this is "not found",
not "does not exist".

### Q2. Has anyone analysed absorption time?

**(ii) Classical per-pixel models — yes, as a one-line rule of thumb.**

- *Zivkovic & van der Heijden, PRL 2006* ([ZvdH06], §3.1, p. 3 of the
  in-press PDF = journal p. 775 assuming continuous pagination from p. 773;
  the journal page number itself was not seen):
  > "For example, if a new object comes into a scene and remains static for
  > some time it will be temporally presented as an additional cluster. Since
  > the old background is occluded the weight πB+1 of the new cluster will be
  > constantly increasing. If the object remains static long enough, its
  > weight becomes larger than cf and it can be considered to be part of the
  > background. If we look at (4), we can conclude that the object should be
  > static for approximately log(1 − cf)/log(1 − α) frames. For example, for
  > cf = 0.1 and α = 0.001 we get 105 frames."

  (cf is "a measure of the maximum portion of the data that can belong to
  foreground objects without influencing the background model", same page.)
  The ICPR 2004 paper (Zivkovic, ICPR 2004, vol. 2, pp. 28–31,
  doi:10.1109/ICPR.2004.1333992) is the usual citation for the OpenCV MOG2
  model; its author PDF (zoranz.net) is no longer online and the archived
  copy could not be retrieved (HTTP 429), so **I could not verify whether the
  same sentence appears in the 2004 paper** — cite the 2006 PRL paper for it.
- *Stauffer & Grimson, CVPR 1999* ([SG99]): **no explicit absorption-time
  formula found.** The relevant statements are: "1/α defines the time
  constant which determines the speed at which the distribution's parameters
  change" (§2.1, p. 4 of author PDF); "Slowly moving objects take longer to be
  incorporated into the background, because their color has a larger variance
  than the background" (§1.2, p. 2); "if an object is stationary just long
  enough to become part of the background and then it moves, the distribution
  describing the previous background still exists with the same µ and σ², but
  a lower ω and will be quickly re-incorporated into the background" (§2.1,
  p. 4); and the background is the first B components with Σω > T (eq. 9,
  §2.2, pp. 4–5). The absorption-time rule log(1−T)/log(1−α) that is often
  attributed to Stauffer–Grimson is therefore, in the sources I read, stated
  by Zivkovic & van der Heijden (with cf = 1 − T), not by Stauffer & Grimson.
- Running average: no primary statement located in the time available (not
  searched in depth).
- Empirical absorption times for a per-pixel Gaussian: Taycher et al. 2005
  report a stop at frame 690 absorbed at frame 719 (Fig. 2 caption, p. 4).

**(i) Online RPCA / robust subspace trackers — not found.** No paper among
NORST/s-ReProCS/NORST-miss/ReProCS (Q1), GRASTA ([GRASTA-arx]), pROST
([pROST]), the Vaswani surveys, Bouwmans et al. 2017, SMD-RPCA, COROLA or
PETRELS gives an absorption time (or a condition for a stationary object to
enter the subspace) as a function of forgetting factor / step size, target
size or contrast. What exists is qualitative: pROST's "slowly incorporate
foreground objects" weight and its step-size advice ("the latter should be
chosen quite low to avoid trailing ghost images of moving foreground
objects", §3.4, p. 6); GRASTA's step-size discussion ("a fundamental tradeoff
between tracking rate and steady-state error", §3.4, p. 10); the ReProCS
observation that recovery needs "some support change of St every few frames"
(Q1); and the CDnet 2014 paper's finding that "Any object which stops moving
for some time, eventually ends up being misdetected" ([CDnet14] §4, p. 7 of
the CVF PDF). Confidence that no explicit absorption analysis exists for
online RPCA: medium (my search could not use citation indices).

**Coordinator's fact (a) — "the weighted PCA's row for each pixel equals the
exponentially weighted least-squares regression of that pixel on the model's
own scores".** This structural statement is **already in the subspace
tracking literature**, though not as an absorption analysis and not for
background models:
- PAST (Yang, IEEE TSP 43(1):95–107, 1995, doi:10.1109/78.365290 —
  bibliographic data verified, **full text not accessible**; content taken
  from the Balzano–Chi–Lu survey, arXiv:1806.04609 = Proc. IEEE
  106(8):1293–1310, 2018, §4.2, p. 12): with the projection approximation,
  "Let the coefficient vector be wℓ = Uℓ−1⊤xℓ, then (25) can be rewritten as
  Un = argmin_U Σℓ λ^{n−ℓ} ‖xℓ − Uwℓ‖², whose solution can be written in a
  closed-form and efficiently found via recursive least-squares."
- PETRELS makes the row decoupling explicit (survey §4.3, p. 13): "The
  objective function in (29) decomposes into a parallel set of smaller
  problems, one for each row of Un [...] Thus the ith row can be estimated by
  solving u^i_n = argmin_u Σℓ λ^{n−ℓ} Ωℓ(i)(xℓ(i) − wℓ⊤u)² [...] Again, the
  problem can be solved efficiently via recursive least-squares."

So: "each pixel's row of the subspace is an exponentially weighted RLS
regression of that pixel on the (projected) scores, with a gain common to all
rows" is PAST/PETRELS. For an SVD-based (Brand) tracker the identity row_i(U S)
= x_i-history projected on the right singular vectors is elementary linear
algebra. **What I did not find anywhere:** the use of this identity to derive
the *absorption dynamics of a stationary target* (the fit on target pixels
climbing with the per-frame leverage h_t = Σ v_k²/s_k², independent of target
size), nor the rank-crossing cascade. Recommendation: present (a) as a
lemma "known in the PAST/PETRELS form" with these citations, and claim
novelty only for its consequences (absorption law, size independence,
interaction with the rank rule).

### Q7. PAST, RLS with forgetting, per-coordinate RLS

- **PAST.** Yang, B., "Projection approximation subspace tracking", IEEE
  Trans. Signal Process. 43(1):95–107, Jan. 1995, doi:10.1109/78.365290
  (Crossref verified; IEEE Xplore page could not be read by my tools, so no
  verbatim quote from the paper itself). Convergence analysis: Yang, B.,
  "Asymptotic convergence analysis of the projection approximation subspace
  tracking algorithms", Signal Processing 50(1–2):123–136, 1996,
  doi:10.1016/0165-1684(96)00008-4 (Crossref verified, not read). PAST
  recursion as reproduced in the Balzano–Chi–Lu survey (Alg. 5, p. 12):
  wn = Un−1⊤xn; βn = 1 + λ⁻¹wn⊤Rn−1wn; vn = λ⁻¹Rn−1wn;
  Rn = λ⁻¹Rn−1 − βn⁻¹vnvn⊤; Un = Un−1 + (xn − Un−1wn)(Rnwn)⊤ (written here in dimension-consistent form) — i.e. every row
  of U receives the same RLS gain Rnwn, and βn⁻¹ is the RLS "conversion
  factor" whose complement is the leverage of the current score vector.
- **Per-coordinate RLS with masks.** PETRELS, Chi, Eldar, Calderbank, IEEE
  TSP 61(23):5947–5959, 2013, doi:10.1109/TSP.2013.2282910, arXiv:1207.6353
  (abstract quote above). Survey: Balzano, Chi, Lu, Proc. IEEE
  106(8):1293–1310, 2018, doi:10.1109/JPROC.2018.2847041 (Crossref verified;
  arXiv v1 read). The survey also states (p. 13) that "Both PAST and PETRELS
  can be regarded as applying second-order stochastic gradient descent".
- **Textbook RLS with exponential forgetting (Haykin, *Adaptive Filter
  Theory*; Ljung & Söderström, *Theory and Practice of Recursive
  Identification*, MIT Press 1983).** **Not verified**: the MIT Press page
  refused automated access (HTTP 403), the Pearson page for Haykin was not
  tried, and Crossref has no record of the books (only a 1985 book review of Ljung & Söderström in
  Optimal Control Appl. Methods 6(1):71–72, doi:10.1002/oca.4660060109,
  which confirms "The MIT Press, Cambridge" and the authors). Do not cite an
  edition/page of Haykin until checked on a physical or library copy;
  PETRELS/PAST give the needed RLS formulas in a citable primary form.
- **Gustafsson, *Adaptive Filtering and Change Detection*, Wiley**: Crossref
  record doi:10.1002/0470841613 (online 16 Oct 2001); print year not
  verified.

### Q4. Published CDnet IOM results

Full table in §4. Key facts:

- **Primary source**: https://changedetection.net/results2014/ , tab
  "Intermittent Object Motion" (58 methods), and
  https://changedetection.net/results2012/ , same category (43 methods);
  accessed 2026-10-23. The category values on the site are **means over the
  six videos of per-video metrics**: I recomputed Re, Pr and F per video from
  the TP/FP/FN counts on each method's page (https://changedetection.net/method/<id>/)
  and the means reproduce the category numbers to four decimals for every
  method checked (e.g. SuBSENSE: Re 0.6578, Pr 0.7957, F 0.6569).
- The IOM category is **the same in CDnet 2012 and 2014** (6 videos:
  abandonedBox, parking, sofa, streetLight, tramstop, winterDriveway — the
  video names were read from the method pages), and methods listed in both
  tables have identical IOM numbers (SuBSENSE, PAWCS, GMM, KDE, SC_SOBS…).
  CDnet 2012 IOM numbers are therefore directly comparable with CDnet 2014
  IOM numbers.
- **Online subspace / RPCA methods on the official site**: only **pROST**
  (CDnet 2012 table, method 157: Re 0.5156, Pr 0.4740, F 0.4127) and the batch
  probabilistic RPCA **GPRMF** (method 98: F 0.4870). No GRASTA, ReProCS,
  incPCP or OR-PCA entry exists on either official table.
- **ViBe: not found** on either official results table (searched the HTML of
  both pages for "ViBe"). Its IOM number would have to come from a paper;
  none was located in the time available.
- **Online RPCA numbers from papers** (not the official server, authors' own
  evaluation on CDnet 2012): [SPM18] Table III (p. 20) gives average F1 for
  IOM: GRASTA 0.35, OR-PCA 0.59, pROST 0.48, incPCP 0.75, simple-ReProCS
  0.70, modified-ReProCS 0.69, Mod-PCP 0.70, GOSUS 0.74, COROLA 0.71,
  OMoG+TV 0.71, OR-PCA-illum 0.56; batch: PCP 0.48, AltProj 0.58, DECOLOR
  0.59, SRPCA 0.80, MSCL 0.80; non-RPCA: PAWCS 0.74, SuBSENSE 0.63, LOBSTER
  0.72. Caution: for methods also on the official server the SPM values
  differ (SuBSENSE 0.63 vs 0.6569, PAWCS 0.74 vs 0.7764, pROST 0.48 vs
  0.4127), so the SPM table is **not** the official protocol. The pROST paper
  itself ([pROST] Tables 1–2, p. 8) reports IOM Re 0.540, Pr 0.488,
  F 0.419 for pROST and Re 0.311, Pr 0.515, F 0.359 for GRASTA (their own
  GRASTA run, threshold 0.2, 25 % of pixels, 3×3 median filter, §5.1 p. 7).
- Bouwmans et al. 2017 ([Bouwmans17-arx] §10.2, Table 30) report CDnet 2014
  results only for the dynamic-background videos — **no IOM numbers**.
- The CDnet 2014 paper's own summary ([CDnet14], p. 7): "Intermittent Object
  Motion: Any object which stops moving for some time, eventually ends up
  being misdetected. A similar situation occurs when a background object is
  removed from the scene." Its Table 6 gives the mean of the top-4 methods
  for IOM: F 0.69 (2012) and 0.68 (2014).

### Q5. Random-matrix results for EWMA covariances and rank-one spikes

**Bulk spectrum of an exponentially weighted (EWMA) sample covariance of
white noise — known, with closed-form edge equation.**
- Potters, Bouchaud, Laloux, "Financial applications of random matrix
  theory: old laces and new pieces", arXiv:physics/0507111 (proceedings of the
  Cracow conference; the Acta Phys. Pol. B 36 (2005) journal reference could
  **not** be verified on the publisher page or in Crossref), §III, pp. 5–6:
  with Eij = ε Σ_{t′≤t−1} (1 − ε)^{t−t′} x_i^{t′} x_j^{t′}, ε = 1/T and
  q = Nε, "ρ(λ) = (1/π) ℑG(λ) where G(λ) solves λqG = q − log(1 − qG)"
  (eq. 30), and the spectrum edges solve "λ± = log(λ±) + q + 1" (eq. 32);
  "as the noise increases (or the characteristic time decreases) the lower
  edge approach zero very quickly as λ− ∼ exp(−q)". They attribute the
  result to ref. [17] = Pafka, Potters, Kondor.
- Pafka, Potters, Kondor, arXiv:cond-mat/0402573 (2004; no journal version
  found in Crossref): abstract, p. 1: "We calculate the spectrum of large
  exponentially weighted random matrices (whose upper band edge needs to be
  known for the implementation of the estimation) analytically, by a procedure
  analogous to that used for standard random matrices." Their model (eq. 3,
  p. 5): Cij = Σ_{k≥0} (1 − α)α^k x_ik x_jk, i.e. α plays the role of our f.
- General theory covering EWMA as a special case: Silverstein & Bai, J.
  Multivariate Anal. 54(2):175–192, 1995 (weighted sample covariance
  (1/N)X T X*; Crossref verified, not read), and Bun, Bouchaud, Potters,
  Physics Reports 666:1–109, 2017 (arXiv:1610.08104 read), §9.1, p. 129,
  which writes EWMA as Mij = Σ_t H_it H_jt with E[H_it H_it′] = δ_tt′(1 − α)α^t
  and notes as open "whether the estimator (6.31) is also valid for outliers"
  — i.e. outlier (spike) behaviour for EWMA covariances is flagged as not
  settled in that review.

**Spikes (BBP) and information-plus-noise.**
- Baik, Ben Arous, Péché, Ann. Probab. 33(5):1643–1697, 2005
  (doi:10.1214/009117905000000233; arXiv math/0403022): the phase transition
  for complex spiked sample covariance (Crossref + arXiv verified; not
  re-read).
- Benaych-Georges & Nadakuditi, Adv. Math. 227(1):494–521, 2011
  (doi:10.1016/j.aim.2011.02.007; arXiv:0910.2120v3 read). Abstract, p. 1:
  "we uncover a phase transition phenomenon whereby the large matrix limit of
  the extreme eigenvalues of the perturbed matrix differs from that of the
  original matrix if and only if the eigenvalues of the perturbing matrix are
  above a certain critical threshold. Square root decay of the eigenvalue
  density at the edge is sufficient to ensure that this threshold is finite."
  Assumption (§2.1, p. 4): "We suppose that Xn and Pn are independent and that
  either Xn or Pn is orthogonally (or unitarily) invariant." They treat both
  additive Xn + Pn and multiplicative (I + Pn)^{1/2}Xn(I + Pn)^{1/2} models
  for an *arbitrary* limiting spectrum µX (p. 3) — which makes their
  threshold θc expressible through the Cauchy transform of the EWMA law
  above. **This combination (BG–N threshold evaluated on the Pafka–Potters–Kondor
  EWMA law) was not found stated anywhere**; it is a direct, citable route to
  the "rank-crossing" threshold in C1(b).
- Rectangular information-plus-noise (singular values of X + rank-r signal):
  Benaych-Georges & Nadakuditi, J. Multivariate Anal. 111:120–135, 2012
  (doi:10.1016/j.jmva.2012.04.019; Crossref verified, not read).
- Rank rules: Gavish & Donoho, IEEE TIT 60(8):5040–5053, 2014
  (doi:10.1109/TIT.2014.2323359; arXiv 1305.5870); Nadakuditi, "OptShrink",
  IEEE TIT 60(5):3002–3018, 2014 (doi:10.1109/TIT.2014.2311661) (both
  Crossref verified, not read).

**Caveat for C1(b).** The EWMA results assume i.i.d. (white) columns; in our
setting the leak is a *persistent* deterministic vector added every frame,
so the "spike" accumulates as (1 − f^D)/(1 − f)‖q‖² (proposal §5.1) and is
not a fixed-rank perturbation independent of the noise in the BG–N sense.
The literature gives the noise edge; the time-to-crossing argument is ours.

### Q6. Floating-point analyses of Brand's incremental SVD

- **Brand's own statement** (LAA 2006, p. 28 — quoted second-hand from
  Zhang 2026, below, because the LAA article and the MERL TR2006-059 full
  text were not accessible to me; the MERL TR PDF contains only the cover and
  abstract): "It is an open question how often this is necessary to guarantee
  a certain overall level of numerical precision; it does not change the
  overall complexity." (The referent of "this" is reorthogonalization.)
- **Fareed & Singler**, "Error analysis of an incremental POD algorithm for
  PDE simulation data", J. Comput. Appl. Math. 368:112525, 2020
  (doi:10.1016/j.cam.2019.112525; arXiv:1803.06313 read), §3, p. 4: "We
  assume all computations in the algorithm are performed in exact arithmetic.
  Therefore, the Gram-Schmidt orthogonalization stage (in lines 23–25) is not
  considered here. [...] We leave an analysis of round-off errors in
  Algorithm 1 to be considered elsewhere." — truncation-error bounds only.
  Their earlier paper (Fareed, Singler, Zhang, Shen, CAMWA 75(6):1942–1960,
  2018, doi:10.1016/j.camwa.2017.09.012; Crossref verified, not read) uses
  modified Gram–Schmidt with reorthogonalization.
- **Zhang, Yangwen, "An Improved Incremental Singular Value Decomposition and
  New Error Bounds", arXiv:2204.05398v3 (v1 11 Apr 2022, titled "An answer to
  an open question in the incremental SVD"; v3 updated 2 May 2026)** — read.
  This is a **direct, recent overlap with C6**. Abstract, p. 1: "In
  floating-point arithmetic, each update multiplies the running singular basis
  by a small orthogonal factor, and the accumulated product loses
  orthogonality unless the basis is reorthogonalized periodically. How often
  this reorthogonalization is needed has been an open question; we answer it
  [...]" and "under a standard probabilistic rounding-error model, we prove
  that the loss of orthogonality of the computed left factor is independent of
  the stream length n and depends on m, the length of each incoming column,
  only through a single √m factor." p. 2: "the original incremental SVD
  multiplies a small accumulator into the running basis at every one of the n
  incoming columns, and the corresponding analysis yields a drift bound that
  grows at least linearly in n, so on long streams periodic
  reorthogonalization is unavoidable." Table 1 (p. 20): "Brand on B holds
  machine precision through n ≈ 6,000, then drifts to ∼ 10−9." Scope: double
  precision MATLAB experiments, weighted inner products (finite-element mass
  matrix), **no forgetting factor, no missing/masked entries, no float32**.
  Our Proposition 8 (linear drift without repair, O(Kur) with repair every K)
  is essentially the "original algorithm" statement in this paper; what
  remains specific to us is the √f down-weighting, masked/imputed columns, and
  the single-precision regime with its interaction with detection thresholds.
- Classical updating-SVD stability: Bunch & Nielsen, Numer. Math.
  31(2):111–129, 1978 (doi:10.1007/BF01397471); Gu & Eisenstat, "Downdating
  the singular value decomposition", SIAM J. Matrix Anal. Appl.
  16(3):793–810, 1995 (doi:10.1137/S0895479893251472) — Crossref verified, not
  read. The 1993 Yale report "A stable and fast algorithm for updating the
  singular value decomposition" (Gu & Eisenstat) was **not found** in Crossref.
- Gram–Schmidt loss of orthogonality / "twice is enough": Giraud, Langou,
  Rozložník, van den Eshof, Numer. Math. 101(1):87–100, 2005
  (doi:10.1007/s00211-005-0615-4); Giraud, Langou, Rozložník, CAMWA
  50(7):1069–1075, 2005 (doi:10.1016/j.camwa.2005.08.009) — Crossref
  verified; Zhang (p. 12) uses the CGS-2 bound of the former.
- Baker, Gallivan, Van Dooren, LAA 436(8):2866–2888, 2012
  (doi:10.1016/j.laa.2011.07.018) and Oxberry et al., IJNME 109(2):198–217,
  2017 (doi:10.1002/nme.5283): Crossref verified, not read.

---

## 3. Closest five and overlap matrix

### 3.1 The five closest papers

**1. Taycher, Fisher, Darrell (WACV/MOTION 2005) — tracker feedback into
background maintenance, probabilistic.** The closest in spirit to the whole
project: a blob tracker with linear dynamics and a per-pixel Gaussian
background filter are combined in one graphical model, and the background
update uses foreground labels *predicted by the tracker* ("the background
model should not be adapted to pixels that the tracking system predicts to be
generated by the foreground objects", p. 3). Against our claims: C4 is
**partially done** — the tracker's predictive distribution already gates the
update (soft labels via belief propagation, an EM-like product of the two
models), but for a per-pixel model, without a Mahalanobis-margin analysis or
a leakage/conditioning trade-off. C2 partially (object dynamics separate a
stopped vehicle from background; no impossibility statement for frame-only
estimators). C1, C3, C5, C6: not addressed (absorption is only measured: a
car stopping at frame 690 is absorbed at frame 719). C7: PETS 2001, not CDnet.

**2. Harville (ECCV 2002) — high-level feedback to per-pixel MoG.** Pixel-wise
positive and negative feedback maps from high-level modules (which "all rely
on dense depth data from a stereo camera") steer the MoG evolution; the
abstract names people who "occlude the background for too long" as the case
to be handled. Which high-level modules (e.g. person detection or tracking)
supply the feedback could not be checked without the full text. Against our claims: the *idea* of C2/C4 (object-level feedback
prevents absorption) is **done for per-pixel models**; no subspace model, no
guarantees, no lock-in analysis (C5), no absorption law (C1). Full text not
read (paywalled) — the comparison rests on the abstract only. Taycher et al.
(p. 2) summarise Harville's paper as "methods have been proposed for using
high-level information to handle global changes (e.g., lights being switched
on and off) [3]" and add "we are not aware of statistically consistent
approaches to incorporating temporal information from object tracking into
background modeling" — so the extent of tracking feedback in Harville's
paper should be checked in the full text before it is characterised in our
related-work section.

**3. Chen, Li, Qin, Hao (Pattern Recognition 2016) — "SMD-RPCA".** The only
low-rank background method found whose low-rank update is gated by previous
detections to keep stopped objects out: "suspend the background updating for
those regions where the detected moving object comes to standstill" and boost
updating of newly exposed background (§7.1, p. 10). Against our claims: C3 is
**partially done** at the algorithmic level (detection-gated low-rank update)
but heuristic, batch-wise (BRP low-rank analysis on frame batches), driven by
appearance saliency rather than a tracker state, and without accuracy
guarantees or drift-bias analysis; C1, C4, C5, C6 not addressed; C7: IOM is
named as a target problem (no CDnet IOM number for this method was found).

**4. Cucchiara, Grana, Piccardi, Prati (TPAMI 2003) — Sakbot.** Object-level
selective update with explicit ghost and shadow classes; explicitly describes
the closed-loop failure we bound: pixel-level selective update "will persist
for all the following frames, preventing the area to be updated in the
background image forever, causing deadlock" (p. 6). Against our claims: C5 is
**partially addressed** (phenomenon named; remedy by object-level reasoning;
no expiry, no verifier, no bound); C2 partially (object-level knowledge
separates moving objects from ghosts, but stopped objects with zero optical
flow fall into the ghost class, i.e. they are absorbed); C1, C3, C4, C6 not
addressed. Per-pixel median background, not a subspace.

**5. Narayanamurthy & Vaswani: NORST (ICML 2018 / JSAIT 2020), s-ReProCS (TIT
2019), NORST-miss (TSP 2019).** The provable state of the art for robust
subspace tracking and subspace tracking with missing data. Against our claims:
C3 **partially done** in a different regime — guarantees for masked
(missing-entry) updates exist, but only if every pixel is missing at most a
0.001/f² fraction of each α-window and the mask is independent of the
coefficients; a long tracker mask violates both. C1: not addressed — the
papers say NORST "tolerates slow moving and occasionally static foreground
objects much better" but give no absorption analysis; the assumption simply
excludes long stops (Q1). C7: the SPM 2018 survey reports CDnet 2012 IOM F1
for many online RPCA methods (Table III). C2, C4, C5, C6: not addressed.

**Runners-up.** Seidel et al. pROST (MVA 2014) — states the C2 conflict
verbatim and suggests weights "could solve this problem in principle", and is
the only online subspace tracker on the official CDnet IOM table; PAST
(Yang 1995) / PETRELS (Chi et al. 2013) — contain the row-wise exponentially
weighted RLS structure behind the coordinator's fact (a), and PETRELS's
per-row masks are the algorithmic template of masked forgetting updates;
Zivkovic & van der Heijden (PRL 2006) — the per-pixel absorption-time rule;
Zhang (arXiv 2204.05398v3, 2026) — floating-point orthogonality analysis of
Brand's iSVD; Rodríguez & Wohlberg gs-incPCP (GlobalSIP 2016) and Porikli et
al. (2008) — dual-rate backgrounds for ghosts/abandoned objects.

### 3.2 Overlap matrix

Cells: **done** / **partial** / **not addressed** (n.a.), with the evidence.
C1 absorption law; C2 ambiguity + object history + quantile horizon; C3
masked-LS accuracy and drift bias; C4 Kalman predictive masks / soft EM; C5
closed-loop persistence bounds (expiry, noisy verifier); C6 float32
numerics of masked forgetting iSVD; C7 CDnet IOM results.

| Paper | C1 | C2 | C3 | C4 | C5 | C6 | C7 |
|---|---|---|---|---|---|---|---|
| Taycher et al. 2005 | n.a. ("incorporated into the background model at frame 719", measured only) | partial (tracker separates stopped object; no impossibility result, no horizon) | n.a. | **partial** ("should not be adapted to pixels that the tracking system predicts to be generated by the foreground objects"; per-pixel) | n.a. | n.a. | n.a. (PETS 2001) |
| Harville 2002 | n.a. | partial (feedback keeps people who "occlude the background for too long") | n.a. | partial ("pixel-wise maps of positive and negative feedback") | n.a. | n.a. | n.a. |
| Chen et al. 2016 (SMD-RPCA) | n.a. | partial (stopped object vs newly-exposed background via saliency) | **partial** ("suspend the background updating for those regions where the detected moving object comes to standstill"; no guarantees) | n.a. (saliency, not tracker) | n.a. | n.a. | n.a. (IOM named, no number found) |
| Cucchiara et al. 2003 (Sakbot) | n.a. | partial (object-level knowledge; zero-flow stopped objects treated like ghosts) | n.a. | n.a. | **partial** ("preventing the area to be updated in the background image forever, causing deadlock"; no bound) | n.a. | n.a. |
| NORST / s-ReProCS / NORST-miss | n.a. (assumption "max-outlier-frac-rowα ≤ b0 := 0.01/f²" excludes long stops) | n.a. | **partial** (missing-data guarantee with "max-miss-frac-rowα ≤ c2/f²" and masks independent of at) | n.a. | n.a. | n.a. | partial via [SPM18] Table III (CDnet 2012 IOM F1 for online RPCA) |
| pROST 2014 | partial (qualitative: ω "small, but non-zero" to "slowly incorporate foreground objects") | **partial** ("The demands are therefore conflicting"; no formal statement, no tracker) | partial (residual-based pixel weights) | n.a. | n.a. | n.a. | done for pROST (official CDnet 2012 IOM F 0.4127) |
| PAST 1995 / PETRELS 2013 | partial (row-wise EW-RLS structure = fact (a); no absorption analysis) | n.a. | partial (PETRELS: masked row-wise RLS, "for each row of the subspace matrix in parallel with discounting") | n.a. | n.a. | n.a. | n.a. |
| Zivkovic & vd Heijden 2006 | **done for per-pixel MoG** ("static for approximately log(1 − cf)/log(1 − α) frames") | n.a. | n.a. | n.a. | n.a. | n.a. | official CDnet (MOG2 = "GMM Zivkovic") |
| Zhang 2026 (arXiv v3) | n.a. | n.a. | n.a. | n.a. | n.a. | **partial** ("the loss of orthogonality of the computed left factor is independent of the stream length n"; no forgetting, masks or float32) | n.a. |
| Porikli et al. 2008; gs-incPCP 2016 | n.a. | partial (dual learning rates separate static from moving; frame-only) | n.a. | n.a. | n.a. | n.a. | n.a. |

No row has **done** in C2 (formal impossibility for causal frame-only
estimators + quantile horizon), C4 for a subspace model, or C5 (bounds).

## 4. CDnet 2014 IOM table

Source: official results pages, accessed 2026-10-23 —
https://changedetection.net/results2014/ (tab "Intermittent Object Motion")
and, for methods only evaluated in 2012, https://changedetection.net/results2012/
(same six IOM videos; identical numbers for methods present in both).
Re = recall, Pr = precision, F = F-measure, each the mean over the 6 videos.
"Sup." = labelled "supervised" on the site. Methods marked † use a
pretrained deep network (semantic segmentation or a network trained on other
videos) but are **not** labelled supervised on the site.

### 4a. Category level (official)

| Method (site id) | Year table | Type | Re | Pr | F |
|---|---|---|---|---|---|
| GMM, Stauffer & Grimson (95) | 2014 | per-pixel MoG | 0.5142 | 0.6688 | 0.5207 |
| GMM, Zivkovic (96) | 2014 | per-pixel MoG | 0.5467 | 0.6458 | 0.5325 |
| KDE, Elgammal (90) | 2014 | per-pixel KDE | 0.5035 | 0.4609 | 0.4088 |
| Euclidean distance (89) | 2014 | basic | 0.5919 | 0.4995 | 0.4892 |
| Mahalanobis distance (97) | 2014 | basic | 0.1607 | 0.5098 | 0.2290 |
| SC_SOBS (122) | 2014 | neural, per-pixel | 0.7237 | 0.5896 | 0.5918 |
| SuBSENSE (139) | 2014 | per-pixel, feedback | 0.6578 | 0.7957 | 0.6569 |
| PAWCS (213) | 2014 | per-pixel, word consensus | 0.7487 | 0.8392 | 0.7764 |
| WisenetMD (524) | 2014 | per-pixel | 0.7398 | 0.7881 | 0.7264 |
| FTSG, flux tensor + split Gaussians (121) | 2014 | per-pixel + motion | 0.7813 | 0.8512 | 0.7891 |
| IUTIS-5 (227) | 2014 | fusion of methods | 0.7047 | 0.8501 | 0.7296 |
| SemanticBGS (475) † | 2014 | per-pixel + semantics | 0.7231 | 0.9149 | 0.7878 |
| RT-SBS-v2 (814) † | 2014 | per-pixel + semantics | 0.9093 | 0.8913 | 0.8946 |
| **pROST (157)** | **2012** | **online subspace tracker** | 0.5156 | 0.4740 | 0.4127 |
| GPRMF (98) | 2012 | batch probabilistic robust MF | 0.6101 | 0.5863 | 0.4870 |
| BSUV-Net 2.0 (1010) † | 2014 | deep, unseen-video | 0.7428 | 0.9693 | 0.8263 |
| FgSegNet_v2 (531) — Sup. | 2014 | deep, supervised | 0.9968 | 0.9955 | 0.9961 |
| FgSegNet_v2_CO (830) — Sup. | 2014 | deep, supervised | 0.9967 | 0.9961 | 0.9964 |
| BSPVGAN (513) — Sup. | 2014 | deep, supervised | 0.9136 | 0.9653 | 0.9366 |

ViBe: **not listed** on either official page. No GRASTA / ReProCS / incPCP /
OR-PCA entries on the official pages.

### 4b. Per video (recomputed from TP/FP/FN on the method pages)

F-measure per video (Re / Pr in brackets where informative):

| Method | abandonedBox | parking | sofa | streetLight | tramstop | winterDriveway | mean F |
|---|---|---|---|---|---|---|---|
| GMM S&G | 0.539 | 0.749 | 0.645 | 0.474 (Re 0.32) | 0.452 (Re 0.34) | 0.265 (Pr 0.16) | 0.521 |
| GMM Zivkovic | 0.526 | 0.718 | 0.652 | 0.497 (Re 0.34) | 0.578 | 0.224 (Pr 0.13) | 0.533 |
| KDE | 0.666 | 0.373 (Re 0.27) | 0.647 | 0.380 | 0.232 | 0.155 | 0.409 |
| SuBSENSE | 0.850 | 0.444 (Re 0.29) | 0.742 | 0.988 | 0.556 (Re 0.42) | 0.362 (Pr 0.24) | 0.657 |
| PAWCS | 0.914 | 0.819 | 0.725 | 0.986 | 0.743 | 0.472 | 0.776 |
| WisenetMD | 0.879 | 0.744 | 0.749 | 0.989 | 0.639 | 0.359 | 0.726 |
| FTSG | 0.899 | 0.617 (Re 0.45) | 0.731 | 0.918 | 0.977 | 0.593 | 0.789 |
| pROST (2012) | 0.544 | 0.075 (Re 0.04) | 0.548 | 0.633 | 0.521 | 0.156 | 0.413 |
| GPRMF (2012) | 0.683 | 0.216 (Re 0.13) | 0.779 | 0.732 | 0.306 | 0.206 | 0.487 |
| FgSegNet_v2 (Sup.) | 0.996 | 0.997 | 0.995 | 0.999 | 0.995 | 0.995 | 0.996 |

Observations relevant to C7: (i) the online subspace tracker pROST has the
lowest recall on *parking* (0.04) of all listed methods and, with KDE, the
lowest F on *winterDriveway* (0.156 vs 0.155) — parking is the video where stopped cars dominate; (ii) low
recall on parking/tramstop/streetLight for MoG and SuBSENSE is consistent with
absorption of stopped objects, low precision on winterDriveway with ghosts /
dynamic background; this is my reading of the numbers, not a claim made by
the site.

### 4c. Paper-reported IOM numbers for online RPCA (not official protocol)

| Method | Source | IOM F (Re, Pr) |
|---|---|---|
| pROST | [pROST] Table 1, p. 8 (CDnet 2012) | 0.419 (0.540, 0.488) |
| GRASTA | [pROST] Table 2, p. 8 (authors' GRASTA run) | 0.359 (0.311, 0.515) |
| GRASTA / OR-PCA / pROST / incPCP / simple-ReProCS / modified-ReProCS / GOSUS / COROLA / OMoG+TV | [SPM18] Table III, p. 20 (CDnet 2012, LRSLibrary-based) | 0.35 / 0.59 / 0.48 / 0.75 / 0.70 / 0.69 / 0.74 / 0.71 / 0.71 (F only) |
| PCP / AltProj / DECOLOR / SRPCA / MSCL (batch) | [SPM18] Table III | 0.48 / 0.58 / 0.59 / 0.80 / 0.80 |
| SuBSENSE / PAWCS (for calibration) | [SPM18] Table III | 0.63 / 0.74 (official: 0.6569 / 0.7764) |

## 5. Per-paper blocks

`[R]` = read (full text or the parts cited); `[A]` = abstract/landing page
only; `[B]` = bibliographic record only.

### NORST — Nearly Optimal Robust Subspace Tracking (ICML 2018; JSAIT 2020) [R]
- Authors / venue / ids: Narayanamurthy, Vaswani; PMLR 80:3701–3709 (2018),
  arXiv:1712.06061; full version IEEE JSAIT 1(3):723–744 (2020),
  doi:10.1109/JSAIT.2020.3040365, arXiv:2006.08030.
- Setting: yt = ℓt + xt + νt, ℓt in piecewise-constant r-dim subspaces,
  sparse outliers xt on support Tt; mini-batch PCA every α frames.
- Assumptions (quoted in Q1): max-outlier-frac-rowα ≤ b0 := 0.01/f²
  (arXiv Def. 4.6, p. 14), α := Cf²r log n, max-outlier-frac-col ≤ c1/µr,
  lower bound on outlier magnitudes, at independent of outlier supports.
- Results: tracking delay O(α), ε-accurate subspace after K = C log(1/ε)
  updates, memory O(nr log n log(1/ε)).
- Relation: C1 assumption excludes long stops (s > b0α); C3 complementary;
  others n.a.
- Use in paper: related work (quote the assumption), baseline if code used.

### s-ReProCS — Provable Dynamic Robust PCA or Robust Subspace Tracking (IEEE TIT 2019) [R]
- Narayanamurthy, Vaswani; TIT 65(3):1547–1577, doi:10.1109/TIT.2018.2872023,
  arXiv:1705.08948.
- Assumption: Theorem 2.2 item 3b "max-outlier-frac-rowα ≤ ρrow := 0.01/f²"
  (p. 6); Model 6.19 (p. 19): object "static for β frames at a time", β = c0τ,
  giving max-outlier-frac-rowα ≤ 2c0.
- Relation: as NORST; the map's description "full theory [of NORST]" is
  wrong — this paper analyses simple-ReProCS; NORST's full theory is JSAIT
  2020.
- Use: related work.

### NORST-miss — Provable Subspace Tracking From Missing Data and Matrix Completion (IEEE TSP 2019) [R]
- Narayanamurthy, Daneshpajooh, Vaswani; TSP 67(16):4245–4260,
  doi:10.1109/TSP.2019.2924595, arXiv:1810.03051. (Map listed "Daneshmand":
  corrected.)
- Assumptions (Thm 2.4, p. 4; Def. 1.3, p. 3): max-miss-frac-rowα ≤ c2/f²
  (table p. 6: 0.001/f²), max-miss-frac-col ≤ c1/µr, "at's are independent of
  the set of missing entries Tt".
- Relation: C3 — the closest guarantee for masked updates; excludes long
  masks and residual-dependent masks.
- Use: related work; contrast in the masked-accuracy section.

### ReProCS (IEEE TIT 2014) [R, parts]
- Qiu, Vaswani, Lois, Hogben; TIT 60(8):5007–5039,
  doi:10.1109/TIT.2014.2331344, arXiv:1211.3754.
- Relevant statements: correctness needs "some support change of St every
  few frames" (abstract); "Even one index change every 50 frames was enough"
  (p. 10).
- Use: related work (support-change requirement).

### Vaswani et al., Robust Subspace Learning (IEEE SPM 2018) [R, parts]
- Vaswani, Bouwmans, Javed, Narayanamurthy; SPM 35(4):32–55,
  doi:10.1109/MSP.2018.2826566, arXiv:1711.09492.
- Results used: Table III (p. 20) CDnet 2012 IOM F1 for online RPCA; IOM
  discussion (p. 18).
- Use: related work; C7 comparison numbers (with protocol caveat).

### pROST (MVA 2014) [R]
- Seidel, Hage, Kleinsteuber; MVA 25(5):1227–1240,
  doi:10.1007/s00138-013-0555-4, arXiv:1302.2073.
- Setting: online subspace tracking, smoothed ℓp cost, running-average
  subtraction, residual-based pixel weights (§3.3, p. 5).
- Statements: conflict quote (§5.2, pp. 8–9); CDnet 2012 IOM Re 0.540,
  Pr 0.488, F 0.419 (Table 1, p. 8); GRASTA IOM F 0.359 (Table 2, p. 8).
- Relation: C2 partial (qualitative), C7 baseline number.
- Use: related work; quote the conflict; baseline.

### Taycher, Fisher, Darrell (WACV/MOTION 2005) [R]
- pp. 120–125, doi:10.1109/ACVMOT.2005.63; journal follow-up CVIU
  108(3):243–260 (2007), doi:10.1016/j.cviu.2006.11.022 [R, first page].
- Setting: per-pixel Gaussian background + blob tracker, dual-chain
  graphical model, approximate filtering by BP on acyclic subgraphs.
- Key quote: p. 3 (see Q3). Result: stopped vehicle absorbed at frame 719
  without feedback; 0 class-2 errors with feedback (Fig. 2).
- Relation: C4 partial (per-pixel), C2 partial; C1/C3/C5/C6 n.a.
- Use: related work — the main prior art for tracker feedback.

### Harville (ECCV 2002) [A]
- LNCS 2352, pp. 543–560, doi:10.1007/3-540-47977-5_36 (Springer page).
- Abstract: pixel-wise positive/negative feedback from high-level modules to
  TAPP-MOG; stereo depth.
- Relation: C2/C4 idea for per-pixel MoG. Full text needed before detailed
  claims.
- Use: related work.

### Cucchiara et al., Sakbot (TPAMI 2003) [R]
- TPAMI 25(10):1337–1342, doi:10.1109/TPAMI.2003.1233909.
- Key quotes: object-based selective update (abstract); "deadlock" (p. 6);
  MVO vs ghost by average optical flow (p. 6–7).
- Relation: C5 partial (names lock-in); C2 partial.
- Use: related work; motivates C5.

### Chen, Li, Qin, Hao — SMD-RPCA (Pattern Recognition 2016) [R, §7.1]
- PR 52:410–432, doi:10.1016/j.patcog.2015.09.033 (author PDF).
- Setting: aligned RPCA on frame batches for non-stationary cameras; low-rank
  prior updated under saliency guidance.
- Key quote: §7.1, p. 10 (Q3).
- Relation: C3 partial (heuristic detection-gated low-rank update).
- Use: related work — closest subspace-side precedent.

### Zivkovic & van der Heijden (PRL 2006) [R]
- PRL 27(7):773–780, doi:10.1016/j.patrec.2005.11.005.
- Key quote: absorption after ≈ log(1 − cf)/log(1 − α) frames (§3.1, Q2).
- Relation: C1 per-pixel analogue (the "MOG2" rule).
- Use: related work; compare with our leverage law.

### Stauffer & Grimson (CVPR 1999) [R]
- pp. 246–252, doi:10.1109/CVPR.1999.784637.
- Statements: "1/α defines the time constant" (§2.1); no explicit absorption
  formula found; also uses Kalman-filter multiple-hypothesis tracking (§2.4)
  but without feedback to the background.
- Use: related work / baseline (official CDnet entry "GMM Stauffer & Grimson").

### PETRELS (IEEE TSP 2013) and Balzano–Chi–Lu survey (Proc. IEEE 2018) [R]
- Chi, Eldar, Calderbank, TSP 61(23):5947–5959,
  doi:10.1109/TSP.2013.2282910, arXiv:1207.6353; Balzano, Chi, Lu, Proc. IEEE
  106(8):1293–1310, doi:10.1109/JPROC.2018.2847041, arXiv:1806.04609.
- Key statements: row-wise discounted RLS with observation masks (Q2, Q7).
- Relation: fact (a) structure; C3 algorithmic template.
- Use: cite for Lemma A (row-wise RLS form); related work.

### PAST (IEEE TSP 1995) [B]
- Yang, TSP 43(1):95–107, doi:10.1109/78.365290. Content via the survey.
- Use: cite for the exponentially weighted RLS view of subspace tracking.

### Zhang, Improved incremental SVD (arXiv 2204.05398v3, 2026) [R]
- Single author; v1 2022 ("An answer to an open question in the incremental
  SVD"), v3 2 May 2026; not peer-reviewed as far as the arXiv record shows (no
  journal-ref).
- Results: loss of orthogonality bounded independently of stream length for
  a batched variant; drift of the original algorithm "grows at least
  linearly in n" (p. 2); experiments in double precision.
- Relation: C6 partial overlap; must be cited and differentiated.

### Fareed & Singler (JCAM 2020) [R, §3]
- doi:10.1016/j.cam.2019.112525, arXiv:1803.06313; exact-arithmetic error
  analysis of Brand-type iSVD with truncation; round-off "left [...] to be
  considered elsewhere" (p. 4).
- Use: related work for C6 (truncation error bound).

### Pafka–Potters–Kondor (2004) and Potters–Bouchaud–Laloux (2005) [R]
- arXiv:cond-mat/0402573; arXiv:physics/0507111.
- Result: EWMA white-noise spectrum, G solves λqG = q − log(1 − qG), edges
  λ± = log λ± + q + 1 with q = N(1 − f) (Potters et al. eq. 32, p. 6).
- Use: tool for the rank threshold in C1(b).

### Benaych-Georges & Nadakuditi (Adv. Math. 2011) [R, abstract and §2.1]
- doi:10.1016/j.aim.2011.02.007, arXiv:0910.2120.
- Assumption: Xn, Pn independent, one of them orthogonally invariant;
  arbitrary limiting spectrum.
- Use: tool — BBP-type threshold for the EWMA noise law.

### CDnet 2014 (CVPRW 2014) [R] and changedetection.net results pages [R]
- Wang et al., pp. 393–400, doi:10.1109/CVPRW.2014.126; results pages
  accessed 2026-10-23.
- Use: benchmark, protocol, official IOM numbers (§4).

### Others located but not read (bibliography verified only) [B]
Skočaj & Leonardis ICCV 2003 (weighted incremental subspace learning); Li,
PR 2004 (incremental robust subspace learning); Oliver et al. TPAMI 2000
(eigenbackground); Rymel et al. ICIP 2004 (adaptive eigen-backgrounds);
COROLA (CVIU 2016; arXiv read for §2.1.1 only); GOSUS (ICCV 2013); CORPCA
(TIP 2018); Masked-RPCA (OJSP 2020); Porikli et al. (EURASIP JASP 2008,
abstract); Rodríguez & Wohlberg gs-incPCP (GlobalSIP 2016); Lin et al.
(TIFS 2015); Heras Evangelio & Sikora (JIVP 2011); Bayona et al. (AVSS 2009);
Maddalena & Petrosino (TNNLS 2013); Tian et al. (TSMC-C 2011). **The
eigenbackground line (Oliver 2000; Rymel 2004; Li 2004; Skočaj–Leonardis
2003) is the most likely place for an older "selective/weighted update of a
PCA background using foreground masks" and should be read before the
related-work section is finalised.**

## 6. Bibliography verification table

Union of `paper/refs.bib` (32 entries) and `06_LITERATURE_MAP.md` §2
(74 entries); 31 refs.bib entries are also in the map, so **75 distinct
references**. Status: **V** verified as given (fields completed where the
starter had none), **C** corrected (something in the starter was wrong or
incomplete in a way that matters), **NF** not found / not verifiable on a
primary page. Source codes as in the header ([CR] Crossref DOI record, [AX]
arXiv, [PMLR], [NIPS] proceedings.neurips.cc, [SPR] Springer, [PDF] read).

| # | Reference (starter key or map item) | In | Status | Verified data / correction | Source |
|---|---|---|---|---|---|
| 1 | candes2011rpca | bib, map | V | JACM 58(3):1–37, 2011, doi:10.1145/1970392.1970395 | CR |
| 2 | chandrasekaran2011rank | bib, map | V | SIOPT 21(2):572–596, doi:10.1137/090761793 | CR |
| 3 | Wright, Ganesh, Rao, Peng, Ma, NIPS 2009 | map | V | NIPS 22 (2009), https://proceedings.neurips.cc/paper_files/paper/2009/hash/c45147dee729311ef5b5c3003946c48f-Abstract.html ; arXiv 0905.0233 is an earlier 4-author version with a different title; not put in the .bib (no DOI/arXiv id for this version) | NIPS, AX |
| 4 | zhou2010stable | bib, map | V | ISIT 2010, pp. 1518–1522, doi:10.1109/ISIT.2010.5513535 | CR |
| 5 | lin2010alm | bib, map | V | arXiv:1009.5055; the arXiv "DOI" field (10.1016/j.jsb.2012.10.010) is unrelated — do not use | AX |
| 6 | bouwmans2014cviu | bib, map | V | CVIU 122:22–34, doi:10.1016/j.cviu.2013.11.009 | CR |
| 7 | Bouwmans et al., CSR 2017 | map | V | CSR 23:1–71, doi:10.1016/j.cosrev.2016.11.001; arXiv:1511.01245 | CR, AX |
| 8 | zhou2013decolor | bib, map | V | TPAMI 35(3):597–610, doi:10.1109/TPAMI.2012.132 | CR |
| 9 | balzano2010grouse | bib, map | V | Allerton 2010, pp. 704–711, doi:10.1109/ALLERTON.2010.5706976; arXiv:1006.4046 | CR, AX |
| 10 | he2012grasta | bib, map | V | CVPR 2012, pp. 1568–1575, doi:10.1109/CVPR.2012.6247848 | CR |
| 11 | feng2013orpca | bib, map | V | NIPS 26 (2013), https://proceedings.neurips.cc/paper_files/paper/2013/hash/8f121ce07d74717e0b1f21d122e04521-Abstract.html ; no DOI/arXiv found, so not put in the .bib | NIPS |
| 12 | rodriguez2016incpcp | bib, map | V | JMIV 55(1):1–18, doi:10.1007/s10851-015-0610-z | CR |
| 13 | Qiu, Vaswani, Lois, Hogben, TIT 2014 | map | C | full title "Recursive Robust PCA or Recursive Sparse Recovery in Large but Structured Noise"; TIT 60(8):5007–5039, doi:10.1109/TIT.2014.2331344 | CR, AX |
| 14 | narayanamurthy2018norst | bib, map | V | PMLR 80:3701–3709; arXiv:1712.06061 | PMLR, AX |
| 15 | "Provable dynamic robust PCA or RST", TIT 2019 | map | C | TIT 65(3):1547–1577, doi:10.1109/TIT.2018.2872023 — analyses **simple-ReProCS**, not NORST; NORST's full theory: JSAIT 1(3):723–744, 2020, doi:10.1109/JSAIT.2020.3040365 | CR, AX |
| 16 | NORST-miss, TSP 2019 | map | C | second author is **Vahid Daneshpajooh** (map: "Daneshmand"); TSP 67(16):4245–4260, doi:10.1109/TSP.2019.2924595 | CR, AX |
| 17 | vaswani2018spm | bib, map | V | SPM 35(4):32–55, doi:10.1109/MSP.2018.2826566 | CR, AX |
| 18 | vaswani2018procieee | bib, map | V | Proc. IEEE 106(8):1359–1379, doi:10.1109/JPROC.2018.2844126 | CR, AX |
| 19 | arXiv:1601.07985 | map | C | arXiv authors Zhan, Lois, Vaswani; the AISTATS 2016 version (PMLR 51:1488–1496) adds **Han Guo** | AX, PMLR |
| 20 | MERL TR2015-027 (ROSETA) | map | C | = Mansour & Jiang, ICASSP 2015, pp. 4065–4069, doi:10.1109/ICASSP.2015.7178735 | CR, MERL page |
| 21 | OR-PCA with MRF | map | V | Javed, Oh, Sobral, Bouwmans, Jung, ACCV 2014 (LNCS, 2015), pp. 284–299, doi:10.1007/978-3-319-16811-1_19 | CR |
| 22 | Depth extended online RPCA | map | V | Javed, Bouwmans, Jung, FCV 2015, pp. 1–6, doi:10.1109/FCV.2015.7103745 | CR |
| 23 | Online box constrained RPCA | map | V | Li, Miao, Li, Wang, Zhang, ICMAI 2018, pp. 26–29, doi:10.1145/3208788.3208797 | CR |
| 24 | Hyper RPCA | map | V | Shao, Pu, Zhou, Wen, Zhang, IEEE TMM 25:112–125, 2023, doi:10.1109/TMM.2021.3121571 | CR |
| 25 | Panoramic RPCA, arXiv:1712.06229 | map | V | Moore, Gao, Nadakuditi, IEEE TCI 5(2):195–211, 2019, doi:10.1109/TCI.2019.2891389 | CR, AX |
| 26 | toyama1999wallflower | bib, map | V | ICCV 1999 vol. 1, pp. 255–261, doi:10.1109/ICCV.1999.791228 | CR |
| 27 | Stauffer & Grimson CVPR 1999 | map | V | pp. 246–252, doi:10.1109/CVPR.1999.784637 | CR, PDF |
| 28 | Zivkovic ICPR 2004 | map | V | ICPR 2004 vol. 2, pp. 28–31, doi:10.1109/ICPR.2004.1333992 (full text not read) | CR |
| 29 | cucchiara2003sakbot | bib, map | V | TPAMI 25(10):1337–1342, doi:10.1109/TPAMI.2003.1233909 | CR, PDF |
| 30 | barnich2011vibe | bib, map | V | TIP 20(6):1709–1724, doi:10.1109/TIP.2010.2101613 | CR |
| 31 | stcharles2015subsense | bib, map | V | TIP 24(1):359–373, doi:10.1109/TIP.2014.2378053 | CR |
| 32 | Maddalena & Petrosino TNNLS 2013 | map | V | 24(5):723–735, doi:10.1109/TNNLS.2013.2242092 | CR |
| 33 | Tian et al. TSMC-C 2011 | map | V | 41(5):565–576, doi:10.1109/TSMCC.2010.2065803 | CR |
| 34 | Sobral & Vacavant CVIU 2014 | map | V | 122:4–21, doi:10.1016/j.cviu.2013.12.005 | CR |
| 35 | davis1970rotation | bib, map | V | SINUM 7(1):1–46, doi:10.1137/0707001 | CR |
| 36 | Wedin BIT 1972 | map | V | 12(1):99–111, doi:10.1007/BF01932678 | CR |
| 37 | yu2015variant | bib, map | V | Biometrika 102(2):315–323, doi:10.1093/biomet/asv008 | CR, AX |
| 38 | Stewart & Sun 1990 | map | NF | no DOI record; publisher page not checked | — |
| 39 | Marchenko & Pastur 1967 | map | V | Math. USSR-Sb. 1(4):457–483, doi:10.1070/SM1967v001n04ABEH001994 | CR |
| 40 | Baik, Ben Arous, Péché 2005 | map | V | Ann. Probab. 33(5):1643–1697, doi:10.1214/009117905000000233 | CR, AX |
| 41 | benaych2011eigen | bib, map | V | Adv. Math. 227(1):494–521, doi:10.1016/j.aim.2011.02.007 | CR, AX |
| 42 | gavish2014optimal | bib, map | V | TIT 60(8):5040–5053, doi:10.1109/TIT.2014.2323359 | CR, AX |
| 43 | Combernoux et al. EUSIPCO 2013 | map | NF | no EUSIPCO 2013 record found; related verified items: ICASSP 2015 (doi:10.1109/ICASSP.2015.7178441), Radar 2014 (doi:10.1109/RADAR.2014.7060457), IEEE TAES 55(1):459–468, 2019 (doi:10.1109/TAES.2018.2847911) | CR |
| 44 | Rong, Aubry, De Maio, Tang, TSP 2021 | map | C | actual title "Adaptive Radar Detection in Low-Rank Heterogeneous Clutter via Invariance Theory", TSP 69:1492–1506, doi:10.1109/TSP.2021.3058447 | CR |
| 45 | "Robust RMT and applications to radar detection", Traitement du Signal 2016 | map | NF | not found in Crossref | — |
| 46 | arXiv:2205.05305 (Unified theory adaptive subspace detection II) | map | V | Addabbo, Orlando, Ricci, Scharf; TSP 70:4939–4950, 2022, doi:10.1109/TSP.2022.3206105 | CR, AX |
| 47 | brand2002isvd | bib, map | V | ECCV 2002, LNCS, pp. 707–720, doi:10.1007/3-540-47969-4_47 (LNCS vol. no. not seen on a primary page) | CR |
| 48 | brand2006fast | bib, map | V | LAA 415(1):20–30, doi:10.1016/j.laa.2005.07.021 | CR |
| 49 | Halko, Martinsson, Tropp 2011 | map | V | SIAM Rev. 53(2):217–288, doi:10.1137/090771806 | CR |
| 50 | musco2015krylov | bib, map | V | NIPS 28 (2015); arXiv:1504.05477 | NIPS, AX |
| 51 | higham2002accuracy | bib, map | V | SIAM, 2nd ed., doi:10.1137/1.9780898718027 | CR |
| 52 | Giraud, Langou, Rozložník et al. | map | V | Numer. Math. 101(1):87–100, 2005 (doi:10.1007/s00211-005-0615-4) and CAMWA 50(7):1069–1075, 2005 (doi:10.1016/j.camwa.2005.08.009) | CR |
| 53 | Kalman 1960 | map | V | J. Basic Eng. 82(1):35–45, doi:10.1115/1.3662552 | CR |
| 54 | barshalom2001estimation | bib, map | V* | Wiley, doi:10.1002/0471221279; DOI record dated 2002-01-04 (online); 2001 print year not verified | CR |
| 55 | Blackman & Popoli 1999 | map | NF | no DOI record found | — |
| 56 | Bewley et al. SORT 2016 | map | V | ICIP 2016, pp. 3464–3468, doi:10.1109/ICIP.2016.7533003 | CR |
| 57 | Wojke et al. DeepSORT 2017 | map | V | ICIP 2017, pp. 3645–3649, doi:10.1109/ICIP.2017.8296962 | CR |
| 58 | zhang2022bytetrack | bib, map | C | full author list (Zhang, Sun, Jiang, Yu, Weng, Yuan, Luo, Liu, Wang); ECCV 2022 LNCS pp. 1–21, doi:10.1007/978-3-031-20047-2_1 | CR |
| 59 | bernardin2008clear | bib, map | V | EURASIP JIVP 2008:1–10, doi:10.1155/2008/246309 | CR |
| 60 | ristani2016idf1 | bib, map | V | ECCV 2016 Workshops, LNCS pp. 17–35, doi:10.1007/978-3-319-48881-3_2 | CR |
| 61 | Luiten et al. HOTA 2021 | map | V | IJCV 129(2):548–578, doi:10.1007/s11263-020-01375-2 | CR |
| 62 | Haykin, Adaptive Filter Theory | map | NF | edition/year not verified | — |
| 63 | Gustafsson, Adaptive Filtering and Change Detection | map | V* | Wiley, doi:10.1002/0470841613 (online 2001-10-16); print year not verified | CR |
| 64 | Tseng 2001 | map | V | JOTA 109(3):475–494, doi:10.1023/A:1017501703105 | CR |
| 65 | Hunter & Lange 2004 | map | V | Am. Stat. 58(1):30–37, doi:10.1198/0003130042836 | CR |
| 66 | Dempster, Laird, Rubin 1977 | map | V | JRSS-B 39(1):1–22, doi:10.1111/j.2517-6161.1977.tb01600.x | CR |
| 67 | Ross, applied probability (any text) | map | NF | not a specific reference; choose a text and verify | — |
| 68 | Krishnamurthy 2016 | map | V | CUP, doi:10.1017/CBO9781316471104 | CR |
| 69 | Le Ny, Feron, Dahleh 2011 | map | V | TAC 56(6):1381–1394, doi:10.1109/TAC.2010.2095970 | CR |
| 70 | Goyette et al. CVPRW 2012 | map | V | pp. 1–8, doi:10.1109/CVPRW.2012.6238919 | CR |
| 71 | wang2014cdnet | bib, map | V | CVPRW 2014, pp. 393–400, doi:10.1109/CVPRW.2014.126 | CR, PDF |
| 72 | cuevas2016lasiesta | bib, map | V | CVIU 152:103–117, doi:10.1016/j.cviu.2016.08.005 (resolves the "confirm on publisher page" item in LITERATURE_NOTES) | CR |
| 73 | Wen et al. UA-DETRAC 2020 | map | V | CVIU 193:102907, doi:10.1016/j.cviu.2020.102907 | CR |
| 74 | Ouaknine et al. CARRADA | map | V | ICPR 2020 (proceedings dated Jan 2021), pp. 5068–5075, doi:10.1109/ICPR48806.2021.9413181 | CR |
| 75 | foroosh2002subpixel | bib | V | TIP 11(3):188–200, doi:10.1109/83.988953 | CR |

**Counts (75 distinct references).** Verified: **69**, of which corrected:
**7** (#13, 15, 16, 19, 20, 44, 58) and verified with an unverified print
year: 2 (#54, 63). Not found / not verifiable on a primary page: **6**
(#38 Stewart & Sun, #43 Combernoux EUSIPCO 2013, #45 robust RMT Traitement du
Signal 2016, #55 Blackman & Popoli, #62 Haykin, #67 Ross). For `paper/refs.bib`
alone: 32/32 verified, 1 corrected (ByteTrack authors), 0 not found.

**Items from `LITERATURE_NOTES.md` "Additions".** pROST: venue verified (MVA
25(5):1227–1240, 2014). Qiu & Vaswani arXiv:1106.3286: verified. Harville
ECCV 2002: verified (LNCS 2352, pp. 543–560). Stauffer–Grimson absorption
rule: not in S&G; located in Zivkovic & van der Heijden 2006. RLS with
forgetting: PAST/PETRELS verified; Haykin and Ljung & Söderström not
verified.

**New verified references added in `refs_verified.bib`** (beyond the starter
list): Taycher et al. 2005, 2007; Porikli et al. 2008; Cheung & Kamath 2005;
Hofmann et al. 2012; Koller et al. 1994; Elgammal et al. 2000; Stauffer &
Grimson 2000; Zivkovic & van der Heijden 2006; PAWCS 2016; SOBS 2008;
Lin et al. 2015; Heras Evangelio & Sikora 2011; Bayona et al. 2009; Bouwmans
2014 (CSR); Chen et al. 2016; COROLA 2016; GOSUS 2013; CORPCA 2018;
Masked-RPCA 2020; MAGRPCA 2016; gs-incPCP 2016; Guo et al. 2014; Qiu & Vaswani
2011; He–Balzano–Lui arXiv 2011; NORST JSAIT 2020; Zhan et al. AISTATS 2016;
Skočaj & Leonardis 2003; Li 2004; Oliver et al. 2000; Rymel et al. 2004;
PAST 1995 and its 1996 analysis; PETRELS 2013; Balzano–Chi–Lu 2018;
Silverstein & Bai 1995; Benaych-Georges & Nadakuditi 2012; OptShrink 2014;
Pafka et al. 2004; Potters et al. 2005; Bun et al. 2017; Zhang arXiv
2204.05398v3; Fareed & Singler 2020; Fareed et al. 2018; Baker et al. 2012;
Oxberry et al. 2017; Bunch & Nielsen 1978; Gu & Eisenstat 1995.
