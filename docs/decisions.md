# Data decisions

How the modelling dataset is built from the source, which choices were made on
the way and why. Each decision says what it costs and where to change it.

All numbers refer to dataset `nsa-cassation-bd624ca242b2`, built from revision
`595f2301` of [JuDDGES/pl-nsa](https://huggingface.co/datasets/JuDDGES/pl-nsa).
They are reproduced by the commands in the README; the tables are in `results/`.

## Background for readers who are not lawyers

A person or company that disagrees with a decision of a public authority (a tax
office, a building inspector) can file a complaint with a voivodeship
administrative court (WSA). The party that loses there, which can also be the
authority, can file a cassation appeal (skarga kasacyjna) with the Supreme
Administrative Court (NSA). NSA either dismisses the appeal, so the WSA judgment
stands, or reverses the WSA judgment.

A docket number such as `II SA/Wa 1234/20` contains a repertory symbol that says
what kind of case it is. The ones that matter here:

| Symbol | Court | Meaning |
| --- | --- | --- |
| `SA` | WSA | complaint against an act of an authority |
| `SAB` | WSA | complaint against an authority's inaction or excessive delay |
| `OSK` | NSA | cassation appeal, General Administrative Chamber |
| `FSK` | NSA | cassation appeal, Financial Chamber |
| `GSK` | NSA | cassation appeal, Commercial Chamber |

## From source to dataset

| Step | Records |
| --- | --- |
| Records in the source (judgments and orders, 1981–2025) | 2,254,392 |
| NSA cassation judgments | 236,030 |
| paired with exactly one WSA judgment | 224,874 |
| NSA ruling decides the appeal on the merits | 224,575 |
| WSA judgment has a statement of reasons | **220,415** |
| of which with a binary label | 217,889 |

47,662 of the labelled rows (21.87%) are granted appeals.

## 1. The source is pinned to one revision

**Decision.** `nsa-download` fetches a fixed commit of the Hugging Face dataset
and checks every file against the published SHA-256.

**Why.** Everyone works on the same bytes, and a later change of the source
cannot silently change our numbers.

**Change it.** `HF_REVISION` in `src/nsa_cassation/config.py`. All counts in this
document then have to be regenerated.

## 2. What counts as a cassation judgment

**Decision.** A record of the Supreme Administrative Court whose type is
`Wyrok NSA` (a judgment, not an order) and whose docket number has the repertory
`OSK`, `FSK` or `GSK`.

**Why.** Judgments decide appeals on the merits; orders (`Postanowienie`) mostly
deal with procedure. Other NSA repertories are not appeals against WSA judgments
(for example `OZ`, `FZ`, `GZ` are complaints against orders).

**Effect.** 236,030 judgments. 4,786 of them, from 2004–2005, have docket numbers
without a division number (`FSK 230/04`); they are included.

## 3. Pairs are found by identifier, not by parsing text

**Decision.** The WSA judgment under review is taken from the
`related_docket_numbers` field of the NSA judgment, which lists related rulings
with their `judgment_id`.

**Why.** The identifier is unambiguous, while a docket number is not: one case
often has several rulings under the same number.

**Check.** In 99.64% of pairs the operative part of the NSA judgment literally
contains the docket number of the paired WSA judgment. A sample of the remaining
814 showed typos, anonymised numbers and joined dockets, with the matching date.

## 4. NSA judgments linked to several WSA judgments are dropped

**Decision.** If an NSA judgment lists more than one WSA judgment, it is left out
(status `several_wsa_links`, 4,484 judgments, 1.9%).

**Why.** In these cases the field holds the history of the case: a first WSA
judgment, the NSA judgment that reversed it, a second WSA judgment. Only one of
them is under review and the field does not say which.

**Cost.** The loss is not random: it removes mostly cases that have already been
to NSA once. Results do not describe such cases.

**Change it.** The judgment under review is named in the operative part of the
NSA judgment ("od wyroku WSA w … z dnia … sygn. akt …"), so these pairs can be
recovered by matching that text. Not done for lack of time.

## 5. One row per WSA judgment

**Decision.** When several NSA judgments review the same WSA judgment (separate
appeals by different parties):

- if their outcomes agree, the earliest is kept (37 others dropped,
  `same_wsa_duplicate`);
- if they differ, all are dropped (1,293 judgments, `same_wsa_conflict`).

**Why.** The model predicts one outcome per WSA judgment, and a judgment with
conflicting outcomes has no single correct label.

## 6. Inaction cases (SAB) stay in

**Decision.** Cases with the `SAB` repertory are kept and marked in the
`wsa_repertory` column.

**Why.** They are ordinary cases with an ordinary cassation appeal; only the
subject differs (whether the authority was late, not whether its decision was
lawful). Their statements of reasons read differently, so a model may do worse
on them, but removing them later is one filter and adding them back would mean
rebuilding the dataset.

**Effect.** 7,124 rows (3.2%). Granted share 20.6%, against 21.9% for `SA` cases.

## 7. The label

**Decision.** The outcome is read from the `decision` field of the NSA judgment,
a list of short phrases typed by court staff. Rules in
`src/nsa_cassation/data/labels.py` assign one of five outcomes:

| Outcome | Meaning | All cassation judgments | `label` |
| --- | --- | --- | --- |
| `dismissed` | appeal dismissed, WSA judgment stands | 180,695 (76.6%) | 0 |
| `granted` | WSA judgment reversed in full | 51,019 (21.6%) | 1 |
| `mixed` | reversed in part, or one appeal granted and another dismissed | 2,669 (1.1%) | empty |
| `other` | no ruling on the merits (reopened proceedings, discontinuance, rejection) | 1,094 (0.5%) | not in the dataset |
| `missing` | field is empty | 553 (0.2%) | not in the dataset |

**Why a rule and not a model.** The field has 727 distinct texts, but a few
phrases cover almost everything and the rest are variants and typos. A rule can
be read and checked line by line: `results/decision-outcomes.csv` lists every
text with the outcome assigned to it.

**Why mixed outcomes have no label.** A partly reversed judgment belongs to
neither class, and there are too few for a third class. They stay in the dataset
(2,526 rows, `nsa_outcome == "mixed"`) and must be dropped for binary
classification; `eda.labelled()` does that.

**A judgement call.** 230 judgments read "reversed the judgment … 2. dismissed
the cassation appeal": two appeals, one successful. The WSA judgment was reversed
in full, yet they are classed as `mixed`, the cautious choice. Treating them as
`granted` is defensible.

**Validation.** The 300-row sample ([label-validation.md](label-validation.md))
was coded blind by an AI language model, and 40 rows of it by a person. The rule
agrees with 228 of the 229 granted or dismissed rows the coders checked (the
exception, S065, is an ambiguously worded rare text); all other
disagreements are rows the rule calls mixed (two appeals, or a partial reversal
with nothing dismissed); after review the person recoded those as mixed.
Results are in section 7 of the report and
`results/label-validation-summary.csv`. Counting mixed as granted was
considered and rejected: a partial reversal may concern a key or a minor point,
and mixed outcomes are only 1.1% of the rows.

## 8. A statement of reasons is required

**Decision.** Rows whose WSA judgment has no statement of reasons in the source
are dropped (4,160 pairs). There is no minimum length.

**Why.** The statement of reasons is the model's main input. Without it only the
operative part remains, about 500 characters saying "dismisses the complaint".

**Why no length threshold.** An earlier version required 2,000 characters. Only
14 rows of the dataset are shorter than that, so the threshold did almost
nothing beyond requiring the text to exist, and "has reasons" is easier to
justify than a number.

**Cost.** 3,707 of the 4,160 dropped pairs are WSA judgments from 2021 on. The
reasons of recent judgments seem not to have been published yet when the source
was taken; this cause is a guess. The granted share of the dropped pairs (21.4%)
is close to the rest.

## 9. Which columns can be model inputs

**Decision.** Columns have one of three prefixes or roles, listed in the sidecar
(`input_columns`, `outcome_columns`):

- `wsa_*`: the WSA judgment, known on the day it was given. **Only these are
  model inputs.**
- `nsa_*`: the NSA judgment. For analysis, validation of the label and for
  looking a case up; never an input.
- `label` and `split`.

**Left out on purpose.** Two fields of a WSA record are filled in after the
appeal and would give the outcome away: `finality` (whether the judgment is
final) and `related_docket_numbers` (which points to the NSA judgment).
`full_text` is left out because it repeats the other text fields.

**Notes added after the appeal inside WSA texts.** 88 WSA operative parts from
2004–2011 (all in `train`; 84 granted) start with a note typed in after the
appeal, such as "W dniu 16 grudnia 2005r NSA uchylił wyrok do ponownego
rozpoznania" or "ORZECZENIE STAŁO SIĘ PRAWOMOCNE W DNIU …".
The dataset keeps the source text unchanged; `eda.strip_nsa_note` removes the
note and must be applied to `wsa_sentence` before modelling.

**No other field shows a leak.** In 2008–2019 every WSA field is filled about
equally often for granted and dismissed appeals. The largest gap is 1.0 point,
for keywords and cited provisions (95.3% and 96.3%). The headnote is present in
0.7% and 0.6%, the judge rapporteur in 99.0% and 99.4%. A dissenting opinion is
more common among granted appeals (0.50% and 0.20%), but it is part of the WSA
judgment. The keywords match those of the NSA judgment about equally often (52%
and 54%), and the articles NSA applies when deciding an appeal (p.p.s.a.
184–189) appear in at most 24 of about 185,000 records. So keywords, cited provisions
and the headnote are inputs like any other `wsa_*` field. Counts:
`notebooks/04_leak_checks.ipynb`, `results/leak-notes.csv`,
`results/leak-keywords.csv`, `results/leak-fill-rates.csv`;
`results/model-metadata-ppsa-articles.csv`.

**Worth knowing.** `wsa_decision`, what the WSA itself ruled, is a strong input:
over all binary-labelled rows, the appeal is granted in 17.1% of cases where the
WSA dismissed the complaint and in 32.2% where it ruled otherwise (17.2% and
34.4% without the `recent` rows, as in the report). It says indirectly who appeals, the
complainant or the authority.

**How "complaint dismissed" is read from `wsa_decision`.** `eda.complaint_dismissed`
is True when the ruling starts with "oddalono skarg…" (ignoring a leading `*` and
case) and no part of it upholds the complaint (uchylono, stwierdzono, zobowiązano,
uwzględniono). Side orders such as lawyer's fees, rejecting a co-complainant's
complaint or refusing a stay keep it True. Until December 2026 only the first part
counted, so a partial outcome was True or False depending on which part came
first; the change sets 24 of 218,982 rulings to False (22 in `train`, 1 each in
`validation` and `test`) and leaves the shares above unchanged at one decimal.
One of the 24 is debatable: "oddalono skargę | uchylono postanowienie organu w
przedmiocie wstrzymania wykonania" annuls only an order on a stay. False also
covers procedural outcomes (59 discontinued, 13 rejected in 2008–2017 training),
which are too few to separate. `nsa-report` must be rerun after this change.

**Judge names are allowed as inputs.** `wsa_judges`, `wsa_presiding_judge` and
`wsa_judge_rapporteur` are known on judgment day, so they are `input` columns like
any other `wsa_*` field. The project does not set out to rate or rank judges, and
coefficients for individual judges are not reported as findings, but a model may
use the names. The metadata model tested them (rapporteur, presiding judge and all
names on the panel, each judge with at least 10, 20 or 50 training cases) on three
validation years, 2016–2018. At its best penalty the model gained about 0.001 AUC
from them (none in 2017), short of the 0.003 set in advance, and lost 0.003–0.005
with a lighter penalty, so the final metadata model leaves them out. Numbers:
`docs/metadata-model.md` (section 6, "Judges"), `results/model-metadata-judges.csv`.

**Open.** `nsa_chamber` follows from the subject of the case and is known when
the appeal is filed, so it could arguably be an input. It is on the `nsa_` side
until the team decides.

## 10. The split is by time

**Decision.** `split` depends only on the date of the WSA judgment:

| Split | WSA judgment date | Rows | Granted |
| --- | --- | --- | --- |
| `train` | before 2018-01-01 | 153,224 | 22.9% |
| `validation` | 2018 | 14,568 | 21.3% |
| `test` | 2019-01-01 to 2020-06-30 | 19,436 | 19.4% |
| `recent` | from 2020-07-01 | 33,187 | 19.1% |

**Why by time.** A model would be used on judgments newer than its training
data, and the granted share drifts (about 25% for judgments from 2011–2014,
below 20% since 2019). Random splits hide that drift and put near-identical
judgments from one series of cases on both sides.

**Why `recent` is separate.** The source ends on 2025-03-05. An appeal takes a
median of about two years and up to 4.7 years (99th percentile for WSA judgments
from 2012–2018). For judgments older than mid-2020 practically all outcomes are
known; for newer ones only the faster appeals are, which is not a representative
sample. `recent` can serve as an extra check but not for headline results.

**Cost.** 15% of the rows are outside train, validation and test.

**Change it.** `SPLIT_STARTS` in `src/nsa_cassation/data/dataset.py`, then rebuild
and update `DATASET_VERSION` in `config.py`.

## 11. The dataset covers appealed judgments only

**Not a choice but a limit.** A row exists only if a cassation appeal was filed
and decided: about a quarter of WSA judgments since 2004. The model answers
"will this appeal be granted", not "is this judgment wrong". Judgments nobody
appealed are probably different from those in the dataset.

## 12. The file name carries a hash

**Decision.** The dataset is `nsa-cassation-<hash>.parquet`, where `<hash>` is
the first 12 hex digits of its SHA-256, with a JSON sidecar next to it. Tables
written to `results/` carry the hash.

**Why.** Two people with the same file name have the same data, and every result
can be traced to the data it came from. Building twice from the same source
gives the same hash (checked).

## Open questions

- Some `wsa_decision` values start with `*` (13,556 rows, for example
  `*Oddalono skargę`). The meaning is unknown. They occur in every year and their
  granted share (23.4%) is close to the rest, so it does not look like a leak.
- Coverage against the official NSA statistics has not been checked.
- The points marked above: recovering pairs with several WSA links (4),
  the 230 two-appeal judgments and manual validation (7), `nsa_chamber` as an
  input (9).
