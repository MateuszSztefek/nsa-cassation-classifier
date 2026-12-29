# Metadata model: what was built, results, open decisions

Step 3 of the analysis plan ([data-report.md](data-report.md), section 2):
logistic regression on structured metadata of the WSA judgment, compared with
the constant and lookup-rule baselines.

Status: branch `metadata-model` (from `consolidate-data-report`). **The test
data (WSA judgments from 2019 to June 2020) were scored once**, after every
choice had been fixed; the results are in section 5. On the test data the
model beats the rule by **+0.017 AUC (95% interval +0.009 to +0.024)**: a real
gain, but below the 0.02 margin, so the report's criterion is not met. The
model is kept as the metadata baseline anyway. All other numbers are on the
validation data (WSA judgments from 2018) and served only to make choices.
They come from sections 1–2 of `notebooks/05_metadata_model.ipynb`.

Dataset `nsa-cassation-bd624ca242b2`. Labelled rows: 151,506 train (123,487 of
them from 2008 on), 14,424 validation, 19,223 test.

## 1. Decisions taken

| Decision | Choice | Reason |
| --- | --- | --- |
| Training window | **2008–2017**, for the model and for the rule | Keywords and cited provisions are missing for 73–82% of judgments from 2004–2006 and 31% from 2004–2007, against 4% from 2008 (report, section 6). Fixed by data quality, not by searching for the best year (section 6 below) |
| Rule baseline | **Learnt from the same years as the model** | A fair comparison: the rule also improves on recent data (validation AUC 0.579 on all years, 0.595 on 2008+) |
| `wsa_thesis` | **A regular input** (whether the judgment has a headnote) | There is no evidence that it is written after the appeal. The headnote's text belongs to the text model |
| WSA ruling | **Only whether the WSA dismissed the complaint** (`wsa_complaint_dismissed`), alone and combined with the subject symbol | The rule baseline uses exactly this. The wording of the ruling phrase (1,000+ variants) is text: it carries a court's own style, and its meaning is left to the text model. The `*` mark at the start of some phrases is dropped too |
| Reading "dismissed" from the ruling | **True only if the ruling starts with a dismissal and no part upholds the complaint** | Before, only the first part counted, so a partial outcome depended on the order of its parts. Checked on examples; 24 of 218,982 rulings change (section 3) |
| No input repeated | **Subject: the code, or its symbol where the code is rare, plus a secondary code. One "not indexed" flag instead of two** | The symbol is the code's first three digits and the list of all codes always holds the main code, so the old inputs said the same thing up to four times. The two missing flags agreed in all but 1 training row (section 6, "Overlap") |
| What counts as metadata | Fields used as categories, codes, counts or yes/no flags; their words are not interpreted | Keeps a clean line between this model and the text model. The one derived yes/no, `wsa_complaint_dismissed`, is the project's established variable (data report, section 7) |
| Year | Kept as a linear term | Slightly better than without it, in both windows |
| `nsa_chamber` | Not an input for now | Open question in the report; used only to split the test results |
| Judges | **Tried, not used** | Allowed as inputs (rating judges is not a goal; `docs/decisions.md` section 9 and the report say so). Over three validation years they add about 0.001 AUC, short of the 0.003 required (section 6, "Judges") |
| Final fit | **Models and rule refitted on 2008–2018** before the test data are scored | The latest year of training helped the model in all three checked years, by 0.007 to 0.035 AUC (section 6, "Training on the latest year") |

## 2. What was built

| File | What it does |
| --- | --- |
| `src/nsa_cassation/models/metadata.py` | Builds the model inputs from `wsa_*` columns, the encoding and logistic regression pipeline (including the code-or-symbol encoder `BackOff`), the grid over `C` and variants, the rule for choosing `C`, coefficients, the importance of each input group, the overlap between inputs, cited articles of a statute (for the leak check) |
| `src/nsa_cassation/eda.py` | `complaint_dismissed`: a ruling with a dismissal and an annulment (or another upholding part) is False whatever the order of the parts |
| `src/nsa_cassation/evaluation.py` | Metrics (AUC, average precision, Brier score), cluster bootstrap by court-month with paired differences, metrics by group, calibration table and plot, Platt recalibration, predictions of the two baselines. Meant to be reused by the text model |
| `notebooks/05_metadata_model.ipynb` | Section 1: training window, variants, `C`. Section 2: overlap between inputs, input groups, coefficients, a series check, the leak check on cited provisions. Section 3: refit on 2008–2018, the test data scored once |
| `tests/test_metadata_model.py`, `tests/test_evaluation.py`, `tests/test_eda.py` | 46 tests in the two new files and 9 new cases for `complaint_dismissed`, on small hand-written frames; the whole suite (204 tests) passes without the data, and ruff is clean |
| `docs/decisions.md` | Section 9: how "complaint dismissed" is read from the ruling, and what the fix changed |
| `results/report-eda-chamber-decision.csv`, `docs/img/eda-by-*.png` | Regenerated by `nsa-report` after the fix; no number in the report's text changes |
| `pyproject.toml`, `uv.lock` | New runtime dependency `scikit-learn>=1.10` (pulls in `scipy`) |

Tables written by sections 1–2, all in `results/` with the dataset hash:

| File | Content |
| --- | --- |
| `model-metadata-start-year.csv` | Validation AUC of model and rule by first training year, 2004–2015 |
| `model-metadata-validation.csv` | The grid: every variant and `C`, trained on 2008+ |
| `model-metadata-overlap.csv` | Overlap of every pair of input columns (Cramér's V, Theil's U) |
| `model-metadata-groups.csv` | Validation AUC without each input group, and with it alone |
| `model-metadata-coefficients.csv` | The 60 largest coefficients of the main model |
| `model-metadata-ppsa-articles.csv` | How often WSA records cite the NSA-side articles of p.p.s.a. |
| `model-metadata-judges.csv` | Validation AUC with and without judges, three years, three thresholds, three `C` |
| `model-metadata-recency.csv` | Validation AUC trained up to one or two years before, model and rule |

Tables written by section 3 (the test data):

| File | Content |
| --- | --- |
| `model-metadata-test.csv` | Test metrics of the four models with intervals, and differences from the rule |
| `model-metadata-test-groups.csv` | Test metrics of the model and the rule by NSA chamber and half-year |
| `model-metadata-test-no-near-duplicates.csv` | The same as `model-metadata-test.csv` without the test judgments that have a near-duplicate in training |
| `model-metadata-criterion.csv` | The report's success criterion, overall and in each group |
| `model-metadata-calibration.csv`, `docs/img/model-metadata-calibration.png` | Predicted against observed share granted, by decile of prediction |

## 3. Inputs

All inputs are derived from `wsa_*` columns (`metadata.features`); a test
checks that the function runs on a frame with no other columns. Categories and
list items with fewer than 50 training rows are grouped (`MIN_COUNT = 50`,
fixed, not tuned). The last column gives the number of encoded inputs when
trained on 2008+ (**781 in total**, 968 before the subject inputs were cleaned
up; the coefficients are these 781).

| Group | Input | Encoding | Columns |
| --- | --- | --- | ---: |
| ruling | `wsa_complaint_dismissed` (`eda.complaint_dismissed`, below) | one-hot, with a `missing` level | 3 |
| subject | **subject code**: the first code (`wsa_case_code`, e.g. 6110 VAT) if it has at least 50 training rows, else its 3-digit symbol (e.g. "611 other") | one-hot, each case in one column | 174 |
| | **secondary code**: the second code of the case, "none" for 85% | one-hot | 22 |
| | **ruling × symbol**, e.g. `True\|611` | one-hot | 82 |
| venue | `wsa_court_short` | one-hot | 16 |
| | `wsa_repertory` (SA / SAB) | one-hot | 2 |
| authority | `wsa_challenged_authority` | one-hot | 91 |
| panel | panel size from `wsa_judges`: 1, 3, other, missing | one-hot | 4 |
| | a dissenting opinion exists | 0/1 | 1 |
| thesis | the judgment has a headnote (`wsa_thesis`, 0.8% of rows) | 0/1 | 1 |
| keywords | `wsa_keywords` | multi-hot | 97 |
| | not indexed: no keywords and, in practice, no cited provisions | 0/1 | 1 |
| legal_bases | cited statutes: `law` of `wsa_legal_bases`, normalised (below) | multi-hot | 282 |
| | log(1 + number of cited provisions) | standardised | 1 |
| lengths | log(1 + days from filing to judgment), log(1 + length of reasons), log(1 + length of the operative part after `eda.strip_nsa_note`) | standardised | 3 |
| year | `wsa_year` as a number (linear trend) | standardised | 1 |

Each multi-hot input also has a `:rare` column: 1 if the case has an item that
is too rare for its own column (counted above).

**Subject codes.** A case lists one or two codes (`wsa_case_type`). The first
is the area of law; its first three digits are the symbol. 164 codes have at
least 50 training rows and get their own column; the other 1,713 cases fall
back to their symbol (43 symbols). The second code, present in 14.8% of cases,
mostly records the kind of act or proceeding: 6560 (8,658 cases, usually next
to a tax code; no description in the data), 6391 (complaints against municipal
council resolutions), 6411 (supervisory decisions), 638 (enforcement), and 658
and 659, which are the inaction and delay (SAB) codes.

**How "complaint dismissed" is read.** True if the ruling starts with "oddalono
skarg…" (ignoring a leading `*` and case) and no part of it upholds the
complaint (uchylono, stwierdzono, zobowiązano, uwzględniono). Checked on the
common phrases and on every ruling that has a dismissal and something else:

| First word of the ruling (training 2008–2017) | Rows | Flag | Granted |
| --- | ---: | --- | ---: |
| oddalono (dismissed) | 85,444 | True | 18.1% |
| uchylono (annulled) | 32,466 | False | 37.9% |
| stwierdzono (void, inaction or delay found) | 3,175 | False | 33.0% |
| zobowiązano (authority ordered to act) | 1,641 | False | 19.6% |
| zasądzono, orzeczono, umorzono, odrzucono, others | about 700 | False | |
| missing | 62 | missing | |

- Side orders keep a dismissal True: lawyer's fees, rejecting a
  co-complainant's complaint, joining cases, refusing a stay.
- Partial outcomes ("Uchylono … w części | Oddalono skargę w części") are False
  in either order. Before the fix they were True when the dismissal came first:
  24 of 218,982 rulings (22 train, 1 validation, 1 test). One of them is
  debatable: "oddalono skargę | uchylono postanowienie organu w przedmiocie
  wstrzymania wykonania" annuls only an order on a stay.
- False also covers procedural outcomes (59 discontinued, 13 rejected). Too
  few to separate.
- The rule baseline and the report use the same function, so `nsa-report` was
  rerun: 17 rows move within one table (chamber × ruling), and no number in the
  report's text changes.

**Why ruling × symbol.** The rule baseline shows that the effect of the WSA
ruling differs by subject (for economic activity, 604: 11.7% against 61.5%
granted). A logistic regression with main effects only cannot represent this,
so it would start below the rule.

**Normalising statute names.** The same act appears under many names: "…
Ordynacja podatkowa - tekst jedn.", "… Ordynacja podatkowa - t.j.", "… r. -
Ordynacja …". `metadata.normalise_law` removes the consolidated-text suffix and
the punctuation, and lower-cases the name. This cuts the distinct names in
training from 2,792 to 2,309, and the names with at least 50 rows from 409 to
303. It does not join an act with its amending acts.

**Left out of the inputs:**

| Input | Why |
| --- | --- |
| `wsa_judges`, `wsa_presiding_judge`, `wsa_judge_rapporteur` (as names) | An optional group (`include=("judges",)`), tried and not used: it adds about 0.001 AUC (section 6). Only panel size is in the model |
| `nsa_*`, including `nsa_chamber` | Outcome side. `nsa_chamber` is still an open question and is used only to split the test results by chamber |
| `wsa_judgment_type` | Repeats the court ("Wyrok WSA w Gliwicach"): one value per court |
| wording of `wsa_decision` | Text (see section 1); the yes/no ruling above is kept |
| court division from the docket number ("III" in "III SA/Po 1415/13") | Divisions are organised by area of law, so this mostly repeats the subject; the docket number is not an input |
| the symbol on its own, the list of all subject codes, "no cited provisions" | Repeat other inputs (section 1) |
| text of `wsa_reasons`, `wsa_sentence`, `wsa_thesis` | For the text model (step 4) |

**Missing values by split:**

| | train | validation | test |
| --- | ---: | ---: | ---: |
| WSA ruling missing | 0.94% | 0.01% | 0% |
| No keywords (and, in practice, no cited provisions) | 15.8% | 3.8% | 5.0% |
| Dissenting opinion | 402 | 26 | 34 |

Keywords and cited provisions are missing in the same rows (all but 1 of
123,487 training rows from 2008), so one flag marks a record that was not
indexed.

## 4. Model and how the choices are made

- `LogisticRegression` with an L2 penalty (sklearn's default solver, lbfgs). sklearn 1.10
  replaced `C` with `alpha = 1/C`. The code passes `alpha` and keeps `C`
  everywhere else, as in the report.
- No class weights and no resampling (report, section 2: probabilities must
  stay meaningful).
- **Grid:** `C` in {0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3} × variants
  (`full`, `no_year`, `no_keywords_legal_bases`), trained on 2008+. One fit
  takes about 2 seconds.
- **Choosing `C`** (`metadata.choose_C`): per variant, the smallest `C`
  (strongest penalty) whose validation AUC is within 0.001 of the best. AUC is
  almost flat from 0.03 to 0.3, so this picks the simpler model when the
  difference is noise.
- **Recalibration:** Platt scaling, fitted on validation predictions and applied
  to test predictions. It corrects for the granted share falling from 22.9% to
  19.4% and does not change AUC. The rule is recalibrated the same way, so
  Brier scores compare like with like.

## 5. Test data: how they were scored, and the results (notebook section 3)

- The models: constant, rule, metadata model, and metadata model without
  keywords and cited provisions. Each is **refitted on 2008–2018** (137,911
  rows) with the settings chosen on validation, and the rule is learnt from the
  same years.
- Recalibration: Platt scaling learnt from the 2018 predictions of the
  2008–2017 fits and applied to the refits, since the refits have seen 2018.
  It changes Brier scores and the calibration plot, not AUC. The constant is
  the 2018 share.
- Section 3 was dry-run end to end with 2007 standing in for the test rows and
  saving switched off, then run once on the test data. Nothing was changed
  after the test results were seen.
- 95% intervals from 1,000 bootstrap resamples of whole court-months
  (`wsa_court` × month of `wsa_date`). The difference from the rule is paired:
  each resample scores both models, so the interval is for the difference
  itself.
- Splits: by NSA chamber, and by half-year (2019-H1, 2019-H2, 2020-H1). The
  report's criterion is a gain of at least 0.02 AUC over the rule in each
  chamber and in both half-years.
- Calibration plot of the metadata model and the rule, by decile of
  prediction.
- Near-duplicates: test judgments whose text has a near-duplicate (MinHash) in
  the 2008–2018 training rows are dropped and everything is scored again.

### Results

19,223 test judgments, 3,721 granted (19.4%). Models and rule trained on
2008–2018.

| Model | AUC (95% interval) | Gain over the rule (95% interval) | Average precision | Brier |
| --- | --- | --- | ---: | ---: |
| constant | 0.500 | – | 0.194 | 0.1565 |
| rule | 0.589 (0.572–0.607) | – | 0.245 | 0.1535 |
| **metadata model** | **0.606 (0.590–0.623)** | **+0.017 (+0.009 to +0.024)** | 0.256 | 0.1534 |

By group (AUC of the model and the rule, and the gain):

| Group | n | Model | Rule | Gain | Criterion (≥ 0.02) |
| --- | ---: | ---: | ---: | ---: | --- |
| 2019-H1 | 7,503 | 0.597 | 0.590 | +0.007 | not met |
| 2019-H2 | 6,786 | 0.606 | 0.579 | +0.027 | met |
| 2020-H1 | 4,934 | 0.618 | 0.600 | +0.018 | not met |
| commercial chamber | 4,092 | 0.713 | 0.683 | +0.029 | met |
| financial chamber | 6,798 | 0.582 | 0.564 | +0.018 | not met |
| general chamber | 8,333 | 0.574 | 0.551 | +0.023 | met |

What this says:

1. **The metadata model is better than the rule, but by less than the report
   asked for.** The gain's interval excludes zero, so it is not chance, but
   its point value (+0.017) is below the 0.02 margin. The criterion (the gain
   overall and in every chamber and half-year) is met in 3 of 6 groups. The
   model is kept as the metadata baseline for the text model.
2. **The gain is positive in every chamber and half-year**, but uneven: from
   +0.007 in 2019-H1 to +0.029 in the commercial chamber.
3. **Both models lose about 0.01 AUC against validation** (model 0.616 →
   0.606, rule 0.595 → 0.589), so the gain shrinks only a little (0.022 →
   0.017). This is the test period being harder, not the model being tuned to
   validation.
4. **Later test data did not score worse.** 2020-H1 is higher than 2019-H1
   for both models, against the expectation in section 6 ("Training on the
   latest year").
5. **Keywords and cited provisions add little.** A side check, the model
   refitted without them, scores 0.602 on test (gain over the rule +0.013,
   +0.005 to +0.020), so they add 0.004 AUC on test and 0.0005 on validation:
   small, and within the noise of either period
   (`results/model-metadata-test.csv`).
6. **Series of near-identical cases do not drive the result.** 79 test
   judgments have a near-duplicate in the 2008–2018 training rows (10 of them
   in the 2008–2017 training split; the report's count of 11 was over all
   rows, not only labelled ones). Without them the gain is +0.0167 (+0.009 to
   +0.024) instead of +0.0171.
7. **The probabilities run a little high.** The Brier score barely beats the
   rule's and is only 0.003 better than the constant's. In the top decile the
   model predicts 35.8% granted where 28.9% were, and deciles 5–6 are about 3–4
   points too high. The Platt correction learnt on 2018 does not fully follow
   the further fall in the granted share. AUC is unaffected.

## 6. Validation results

### Training window

How the validation AUC depends on the first training year (full model, C 0.1;
the rule learnt from the same years):

| First year | Rows | Keywords missing | Model AUC | Rule AUC | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2004 | 151,506 | 15.8% | 0.6039 | 0.5791 | 0.025 |
| 2005 | 146,408 | 13.8% | 0.6063 | 0.5816 | 0.025 |
| 2006 | 138,289 | 9.8% | 0.6084 | 0.5867 | 0.022 |
| 2007 | 130,853 | 6.2% | 0.6114 | 0.5926 | 0.019 |
| **2008** | **123,487** | **3.9%** | **0.6157** | **0.5945** | **0.021** |
| 2009 | 116,211 | 4.0% | 0.6095 | 0.5928 | 0.017 |
| 2010 | 107,565 | 4.1% | 0.6086 | 0.5930 | 0.016 |
| 2011 | 97,214 | 4.2% | 0.6108 | 0.6012 | 0.010 |
| 2012 | 85,939 | 3.9% | 0.6126 | 0.6059 | 0.007 |
| 2013 | 73,648 | 3.2% | 0.6147 | 0.6055 | 0.009 |
| 2014 | 59,685 | 3.3% | 0.6146 | 0.6060 | 0.009 |
| 2015 | 45,069 | 3.3% | 0.6211 | 0.5976 | 0.024 |

- Leaving out the oldest years helps the model and the rule. Most of the change
  happens by 2008, when keywords become filled.
- From 2007 on, the model's AUC lies between 0.609 and 0.621. One validation
  AUC has a standard error of about 0.006 (Hanley and McNeil), so these
  differences are mostly noise. 2008 is the cut-off fixed by data quality.
  Taking the best year from this table would fit the validation data.
- The gain over the rule shrinks as the training years get later, from about
  0.02 to under 0.01, because the rule gains more from recent data than the
  model does. **2008 is one of the more favourable start years for the model**,
  which the report should say.

### Variants and `C` (trained on 2008+)

Baselines: constant AUC 0.500 (average precision 0.213, Brier 0.168);
**rule AUC 0.5945** (average precision 0.284, Brier 0.166).

| C | full | no year | no keywords / legal bases |
| ---: | ---: | ---: | ---: |
| 0.001 | 0.6021 | 0.6016 | 0.6013 |
| 0.003 | 0.6106 | 0.6096 | 0.6098 |
| 0.01 | 0.6152 | 0.6133 | 0.6144 |
| 0.03 | **0.6163** | 0.6141 | 0.6158 |
| 0.1 | 0.6157 | 0.6134 | 0.6147 |
| 0.3 | 0.6161 | 0.6135 | 0.6139 |
| 1 | 0.6140 | 0.6115 | 0.6132 |
| 3 | 0.6136 | 0.6106 | 0.6117 |

| Variant | C | Inputs | AUC | Gain over rule | Avg. precision | Brier (not recalibrated) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **full** | **0.03** | **781** | **0.6163** | **+0.022** | 0.297 | 0.1638 |
| no year | 0.01 | 780 | 0.6133 | +0.019 | 0.297 | 0.1641 |
| no keywords / legal bases | 0.03 | 400 | 0.6158 | +0.021 | 0.297 | 0.1637 |

What this says:

1. **The model beats the rule by 0.022 AUC on validation: just above the 0.02
   margin.** The test result may well fall below it. That would be a finding
   in itself: metadata beyond the rule's two facts adds little.
2. **Cleaning up the subject inputs cost nothing:** 781 inputs instead of 968,
   and the validation AUC is 0.6163 against 0.6152 (within noise).
3. **Leaving out the wording of the ruling cost 0.014 AUC** (0.6295 with the
   phrase as categories). About 40% of the earlier gain came from the phrase.
   The text model will show how much of it is real.
4. **Leaving out keywords and cited provisions costs 0.0005 AUC.**
5. **The year term adds 0.003.**
6. `choose_C` picks 0.03, the best `C` here (0.01 is 0.0011 below it, just
   outside the tolerance).

### Judges

The panel (judge rapporteur, presiding judge, all names on the panel, names
normalised by `metadata.normalise_judge`) as an optional group, on three
validation years each trained on 2008 to the year before. Judges get a column
of their own from 10, 20 or 50 cases. Mean AUC over 2016–2018:

| | C 0.01 | C 0.03 | C 0.1 |
| --- | ---: | ---: | ---: |
| without judges | 0.6337 | **0.6352** | 0.6350 |
| judges, 10+ cases | 0.6363 | 0.6360 | 0.6308 |
| judges, 20+ cases | 0.6360 | 0.6352 | 0.6304 |
| judges, 50+ cases | **0.6365** | 0.6360 | 0.6317 |

Each at its best `C`, the gain from judges is +0.0011, +0.0008 and +0.0013 for
the three thresholds; by year (50+) +0.0020 in 2016, −0.0001 in 2017 and
+0.0018 in 2018. That is short of the 0.003 fixed in advance, and absent in
2017, so judges are not used. The threshold hardly matters. With a lighter
penalty (C 0.1) judges cost 0.003–0.005: the model learns noise about
individual judges. 19% of test cases have a judge rapporteur with fewer than 50
training cases.

### Training on the latest year

Each year predicted by models trained on 2008 up to the year before
(`last_year`) and up to two years before (`year_before`), C 0.03; the rule
learnt from the same years:

| Year | Model, year before | Model, last year | Gain | Rule gain | Model's gain over rule changes by |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2016 | 0.6093 | 0.6448 | +0.035 | +0.025 | +0.011 |
| 2017 | 0.6127 | 0.6445 | +0.032 | +0.038 | −0.006 |
| 2018 | 0.6094 | 0.6163 | +0.007 | +0.002 | +0.005 |

- The latest year helps the model in every year, so the final models are
  refitted on 2008–2018.
- It helps the rule almost as much, so the gain over the rule changes little
  (+0.003 on average).
- **The gain over the rule varies a lot by year:** +0.040 in 2016, +0.012 in
  2017, +0.022 in 2018 (last-year models). The 0.02 margin can fail on the test
  period by chance alone.
- Predictions get worse the further they reach from the training years. The
  test period runs 1.5 years past 2018, so 2020-H1 will probably score lower
  than 2019-H1. (On test it did not: section 5.)

### Overlap between inputs

`metadata.associations` on the training window, every input as categories
(lists as their combination, numbers as deciles, values under 50 rows as
`rare`). Cramér's V is symmetric (1 = one-to-one); Theil's U is one-way: the
share of what there is to know about one column that the other column tells.

| Pair | Cramér's V | Theil's U | Meaning | Done |
| --- | ---: | ---: | --- | --- |
| keywords missing, legal bases missing | 1.000 | 1.000 | one fact twice | **one flag dropped** |
| keywords, keywords missing | 1.000 | 1.000 one way | the flag is the empty list | kept: the multi-hot of an empty list is all zeros, so the flag carries it |
| symbol, ruling × symbol | 0.979 | 0.997 | the combination contains the symbol | kept: the symbol is no longer an input of its own |
| code, symbol | 0.962 | 0.983 | the code determines the symbol | **code or symbol, never both** |
| secondary code, repertory | 0.881 | 0.717 | 658 and 659 are SAB codes | kept: they cover 2,649 of 3,467 SAB cases |
| ruling, ruling × symbol | 0.744 | 0.993 | the combination contains the ruling | kept: a main effect and its interaction |
| subject, keywords, authority, statutes | 0.49–0.68 | 0.42–0.69 | describe the same area of law in different detail | kept |
| ruling, length of the operative part | 0.570 | 0.579 | a dismissal is short | kept |

Overlap does not hurt the predictions: the L2 penalty spreads a shared effect
over the columns that carry it. It does make single coefficients harder to
read, which is why exact repeats are removed.

### What the model needs: input groups

Validation AUC without each group, and with that group alone (2008+, C 0.03;
full model 0.6163):

| Group | AUC without it | AUC lost | AUC with this group alone |
| --- | ---: | ---: | ---: |
| subject (includes ruling × subject) | 0.6039 | **0.0124** | **0.596** |
| panel (size, dissent) | 0.6099 | 0.0065 | 0.523 |
| venue (court, SA/SAB) | 0.6109 | 0.0054 | 0.539 |
| ruling (yes/no) | 0.6138 | 0.0025 | 0.564 |
| year | 0.6141 | 0.0022 | 0.500 |
| authority | 0.6149 | 0.0015 | 0.508 |
| lengths | 0.6151 | 0.0013 | 0.539 |
| legal bases | 0.6161 | 0.0002 | 0.543 |
| keywords | 0.6163 | 0.0000 | 0.530 |
| thesis | 0.6164 | −0.0001 | 0.500 |

- **The subject group contains ruling × subject**, which also holds the yes/no
  ruling. So removing the ruling group costs only 0.0025, and the subject group
  alone (0.596) already matches the rule (0.5945).
- **Panel** includes the dissenting opinion. A dissent raises the odds of a
  granted appeal 1.4 times (42.2% granted, against 23.7% overall).
- **Keywords and the headnote flag add nothing** once the other inputs are in.

### The largest coefficients, with the values behind them

Coefficients are in log-odds; the odds ratio (OR) is their exponent. The
penalty is lighter than before (C 0.03 against 0.01), so coefficients are
larger. Cases and granted shares are for training 2008–2017 (the overall share
is 23.7%).

| # | Input = value | OR | Cases | Granted | Raw values and where the cases come from |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | statute = Minister of Economy regulation of 30 July 2001 on technical requirements for gas networks | **6.70** | 233 | 98.7% | Property tax (6115) 229, SKO 229. **WSA Poznań 211, 2014–2016**: a series |
| 2 | not dismissed × 604 (economic activity) | 2.21 | 1,414 | 62.5% | "Uchylono decyzję I i II instancji" 636; games of chance (6042) 1,268; customs chamber director 1,141 |
| 3 | not dismissed × 630 (customs) | 2.07 | 560 | 57.0% | "Uchylono zaskarżoną decyzję" 237; customs chamber director 552 |
| 4 | dismissed × 604 | 0.49 | 4,583 | 11.5% | "Oddalono skargę"; games of chance 4,102; peak 2016 (1,590) |
| 5 | statute = act on bridging pensions (2008) | 1.91 | 82 | 76.8% | Labour inspector 82. **WSA Lublin 63, all 2011**: a series |
| 6 | complaint dismissed = True | 0.54 | 85,408 | 18.1% | the rule's main fact |
| 7 | statute = Minister of Finance regulation of 2003 on games and mutual bets | 1.79 | 157 | 60.5% | Customs chamber 153; games of chance |
| 8 | secondary code = 6110 (VAT as the second code) | 1.79 | 1,194 | 29.9% | Main code 6560 (473) or 6300 customs (390) |
| 9 | dismissed × 648 (public information, press law) | 1.78 | 560 | 30.5% | Authority "Inne" (other) 152; mostly SAB cases |
| 10 | keyword = "Podatki inne" (other taxes) | 0.57 | 680 | 10.7% | Customs 361, tax chamber 116 |
| 11 | subject code 6320 (social assistance benefits) | 0.58 | 1,280 | 8.1% | SKO 1,257; spread over courts |
| 12 | subject code 6035 (fees and fines for oversized vehicles) | 1.71 | 675 | 40.4% | Road transport inspector 650; **WSA Warsaw 643** |
| 13 | a dissenting opinion | 1.70 | 358 | 42.2% | Wrocław 97, Warsaw 84 |
| 14 | statute = 2011 amendment to the gambling act | 1.59 | 193 | 58.5% | Customs chamber 169; games of chance |
| 15 | not dismissed × 648 | 0.63 | 1,120 | 20.7% | "Zobowiązano do dokonania czynności" (authority ordered to act) 234: in information cases, appeals against WSA wins rarely succeed |
| 16 | statute = act on toll motorways (1994) | 0.64 | 216 | 6.0% | Customs chamber 199; peak 2010 |
| 17 | statute = EU Regulation 1306/2013 (common agricultural policy) | 1.56 | 60 | 55.0% | Agency for agriculture 59. **All 2017, WSA Poznań 42**: a series |
| 18 | secondary code = 6300 (customs as the second code) | 0.64 | 209 | 4.3% | Main code 6110 VAT 196; Gliwice 102, Gorzów 64 |
| 19 | statute = press law (1984) | 1.54 | 104 | 47.1% | Public information (648) 71 |
| 20 | statute = energy taxation directive 2003/96 | 1.51 | 563 | 28.8% | Excise (6111) 527; Gliwice 227 |

Numeric inputs and flags (per standard deviation, or for 1 against 0):
dissent 1.70; not indexed 1.25; year 0.93; headnote 0.93; length of the
operative part 0.93; number of cited provisions 0.96; days in court 0.96;
length of reasons 0.98.

What the examples show:

1. **The top of the list mixes general patterns and series.** General: the WSA
   ruling, ruling × subject (economic activity, customs, public information),
   social assistance, a dissent. Series: gas networks (now the largest
   coefficient again, OR 6.7 against 2.8 at C 0.01), bridging pensions, the
   2017 agricultural cases in Poznań, oversized vehicles in Warsaw.
2. **Games of chance are the largest subject behind the effects** (#2, #4, #7,
   #14). This is a wave of cases from 2012–2017 about gaming machines, and it
   may not continue into the test period.
3. **The secondary code adds something of its own** (#8, #18): VAT as a second
   code to a customs case is not the same as a VAT case.
4. **No coefficient points to information added after the appeal.**

## 7. Evidence on leakage

Every input was checked for signs that it is completed after the appeal. None
shows any, so all of them, keywords, cited provisions and the headnote
included, are regular inputs:

1. **Fill rates (notebook 04):** in 2008–2019 every WSA field is filled about
   equally often for granted and dismissed appeals. The largest gap is 1.0
   point, for keywords and cited provisions (95.3% and 96.3%); the headnote is
   present in 0.7% and 0.6%. A dissenting opinion is more common among granted
   appeals (0.50% and 0.20%), but it is part of the WSA judgment. Keywords
   match the NSA judgment's keywords about equally often (52% and 54%)
   (`results/leak-fill-rates.csv`, `results/leak-keywords.csv`).
2. **Predictive value:** removing keywords costs nothing, and removing cited
   provisions costs 0.0002 AUC. On their own they reach 0.530 and 0.543. A
   field that encoded the outcome would be far stronger.
3. **NSA-side articles (new):** articles 184–189 of p.p.s.a. are what NSA
   applies when it decides a cassation appeal (185 and 188: reversal). If WSA
   records were updated after the appeal, they would cite them. Out of about
   185,000 labelled rows:

   | Article | Rows citing it | Share of granted | Share of dismissed |
   | ---: | ---: | ---: | ---: |
   | 145 (WSA annuls the decision) | 9,841 | 9.87% | 5.08% |
   | 151 (WSA dismisses the complaint) | 28,823 | 13.12% | 19.49% |
   | 184 | 2 | 0% | 0.002% |
   | 185 | 8 | 0.011% | 0.003% |
   | 186 | 1 | 0% | 0.001% |
   | 187 | 10 | 0.008% | 0.006% |
   | 188 | 3 | 0% | 0.002% |
   | 189 | 0 | 0% | 0% |

   The NSA-side articles practically never appear. Articles 145 and 151 differ
   by outcome because they repeat the WSA ruling, which is known on judgment
   day and is an input anyway.

The model without keywords and cited provisions is a side check of what
these two inputs add, not a leak check: 0.0005 AUC
on validation and 0.004 on test (section 5).

## 8. Deviations from the plan

| Plan | Done | Why |
| --- | --- | --- |
| `wsa_judgment_type` as an input | Dropped | Repeats the court |
| Cited provisions | At the level of the statute, names normalised | Articles are too sparse; raw names split one act into many |
| 2008+ as a robustness check | The main training window, for model and rule | Decided (section 1) |
| `C` "chosen on validation" | Chosen with a 0.001 tolerance rule | AUC is flat over `C` |
| The WSA ruling | Only yes/no, alone and with the subject | The wording is text (section 1) |
| Subject code and symbol | One input: the code, or its symbol where the code is rare; plus the secondary code | No input repeated (section 1) |
| | `:rare` column for every list input | Captures rare keywords and statutes; also needed so the encoder never produces zero columns |
| | Rule recalibrated like the model | Fair Brier comparison |

## 9. Not done yet

- Results for SAB cases and per court (step 5 of the plan).
- The report: step 3 text, the 2008 training window, the rule learnt on 2008+,
  the refit on 2008–2018, the line between metadata and text, and
  `docs/plan.md`. The model's results stay in this write-up.

## 10. Decisions taken before the test run

1. **Series of near-identical cases** (section 6): the model is kept as it is.
   The gas-network series is the largest coefficient (OR 6.7). The test data
   show whether such patterns carry over, and the subgroup results will show
   how much the model relies on them. Changing the inputs now would be one more
   choice made on validation.
2. **Rule for choosing `C`**: the 0.001 tolerance stays.
3. **The 11 test judgments with near-duplicates in training**: the check
   without them was added to section 3 before the test run, so that everything
   about the test data was fixed before it was opened (results in section 5).
4. **`MIN_COUNT = 50`**: fixed, not tuned.

## 11. How to check it yourself

```bash
uv run pytest tests/test_metadata_model.py tests/test_evaluation.py -v
uv run ruff check . && uv run ruff format --check .
```

To reproduce sections 1–2 without touching the test data, run the notebook up
to section 2 in JupyterLab. The tables in `results/` must come out identical:
the fits are deterministic.

Things worth a second look by a person:

- `metadata.features`: does each input mean what the table in section 3 says?
- `normalise_law`, and the tests listing which spellings it joins.
- `evaluation.rule_predictions`: the rule's fallbacks (a combination not seen in
  training, or no ruling at all).
- `evaluation.bootstrap`: weights = how often each court-month was drawn.
- Section 3 of the notebook. It has been run on the test data once; rerunning it
  must not be used to change any choice.
