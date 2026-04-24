# Publication-Readiness Rubric

Three gates. All three must pass.

## Gate 1 — Adversarial reviewer clearance

In the final iteration, a fresh reviewer pass evaluates the latest manuscript-facing package and the underlying canonical artifacts. Gate 1 passes when:

- No critique is marked “major revision would be required”
- No critique flags a core validity issue
- No critique finds a mismatch between manuscript-facing numbers and current canonical artifacts
- At most 2 minor revision points remain, and each is addressed in limitations or by a tracked follow-up note

## Gate 2 — Quantitative checklist

Every applicable item must be passed or explicitly marked N/A with a reason. Items marked core cannot be N/A.

**Core items (all domains):**

- [ ] Primary result has a confidence measure
- [ ] At least one fair and recent baseline
- [ ] No train/test leakage
- [ ] Reproducibility: every figure or table has a source command
- [ ] Limitations section names real limitations
- [ ] No fabricated references
- [ ] Manuscript-facing numbers trace to named canonical artifacts
- [ ] No stale copied benchmark numbers remain from older report versions

**Env-tox / epi items** (core when real NHANES or similar observational case studies are used):

- [ ] LOD handling is documented and either cycle-specific or clearly labeled as provisional
- [ ] Survey-weight usage or non-usage is documented
- [ ] Observational claims are kept non-causal
- [ ] Missing data handling is documented
- [ ] Sensitivity analysis exists for key epidemiologic choices

**ML-weighted items** (core for this project):

- [ ] Ablations cover every architectural or methodological claim
- [ ] Baselines are tuned comparably to the proposed method
- [ ] Multiple seeds are reported for learning-based results
- [ ] No hyperparameter tuning on the test set
- [ ] Compute or runtime fairness is reported for comparison-heavy claims
- [ ] Surrogate vs canonical implementations are labeled explicitly
- [ ] Predictive claim language matches the evidence: use “TabPFN-class / not statistically distinguishable” unless stronger superiority evidence exists
- [ ] Any “stronger” or “superior” interpretability claim is backed by direct artifact-level evidence or recovery/calibration comparisons, not by prose alone

**Statistical items** (core for this project):

- [ ] Test assumptions are checked or the choice of robust test is justified
- [ ] Pre-specified vs post-hoc analyses are clearly distinguished
- [ ] Multiple testing correction is applied where needed
- [ ] Effect sizes are reported alongside p-values when inferential claims are made
- [ ] Nested structure across datasets and seeds is handled honestly in reporting

## Gate 3 — Manuscript package readiness

Pass when all of the following exist and are current:

- Updated manuscript draft or manuscript-facing text package under `outputs/manuscript/`
- Updated figure and table assets tied to named canonical artifacts
- Updated benchmark or paper-readiness summary aligned with the latest artifacts
- `outputs/manuscript/FINAL_REPORT.md` with artifact map and exact reproduction commands
- No stale manuscript-facing number that contradicts the current canonical evidence

# Integrity checklist (runs every iteration)

Run this at the end of Phase 3. For each item, state pass, fail, or N/A with reason.

- [ ] No peeking
- [ ] No silent multiple testing
- [ ] No cherry-picked baseline
- [ ] No unjustified outlier removal
- [ ] No asymmetric tuning
- [ ] No leakage
- [ ] No scope creep in claims
- [ ] No fabricated citations or data
- [ ] No stale copy-forward numbers from older benchmark versions
- [ ] No surrogate-to-canonical label slippage
