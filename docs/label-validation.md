# Coding the label validation sample

The outcome label is assigned by a rule that reads a short field of the NSA
judgment. To know how often the rule is right, people read a sample of judgments
and code the outcome themselves, without seeing what the rule said.

## Files

- `results/label-validation-sheet.csv`: 300 judgments to code. Open it in a
  spreadsheet program.
- `results/label-validation-key.csv`: what the rule assigned. **Do not open it
  until you have finished coding.**

Work on a copy named after you, for example
`results/label-validation-sheet-julia.csv`, and commit that copy. If two people
code the same rows, the agreement between them is reported as well.

## What to fill in

For every row read `nsa_sentence`, the operative part of the NSA judgment. If it
is not enough, open `nsa_url` for the full text.

**`human_outcome`**: one of these words.

| Value | When |
| --- | --- |
| `dismissed` | NSA dismisses the cassation appeal ("oddala skargę kasacyjną"). The WSA judgment stands. |
| `granted` | NSA reverses the whole WSA judgment ("uchyla zaskarżony wyrok"), whatever it does next: sends the case back, dismisses the complaint itself, or also reverses the authority's decision. |
| `mixed` | NSA reverses the WSA judgment only in part ("uchyla zaskarżony wyrok w części", "w pozostałym zakresie oddala"), or there are several appeals and one is granted while another is dismissed. |
| `other` | No ruling on the merits of a cassation appeal: proceedings reopened or discontinued, appeal rejected ("odrzuca"), judgment rectified. |

Costs of proceedings ("zasądza zwrot kosztów") do not matter for the outcome.

**`human_pair_ok`**: `yes` if the operative part names the WSA judgment given in
`wsa_docket_number` and `wsa_date` as the judgment under review ("od wyroku
Wojewódzkiego Sądu Administracyjnego w … z dnia … sygn. akt …"), `no` if it names
another one. A docket number with a typo or an anonymised one (`[...]`) counts as
`yes` when court and date match.

**`coder`**: your name. **`comment`**: anything unclear; write it down rather
than guess.

## Scoring

```bash
uv run nsa-label-sample --score results/label-validation-sheet-julia.csv
```

prints the agreement per stratum and a table of assigned against coded outcomes,
and writes `results/label-validation-summary.csv`. Give two sheets to also get
the agreement between coders (share and Cohen's kappa).

## How the sample was drawn

300 rows of the dataset, with a fixed random seed:

| Stratum | Rows | Drawn from |
| --- | --- | --- |
| `dismissed` | 100 | rows labelled dismissed |
| `granted` | 100 | rows labelled granted |
| `mixed` | 50 | rows with a mixed outcome |
| `rare_text` | 50 | rows whose decision text is shared by at most 20 rows, where the rule is most likely to fail |

The first three strata estimate how often each label is right. `rare_text` is a
stress test and must not be mixed into those estimates: it over-represents
unusual judgments.

Rerunning `uv run nsa-label-sample --force` on the same dataset version gives the
same 300 rows. It overwrites the empty sheet, never your named copy.
