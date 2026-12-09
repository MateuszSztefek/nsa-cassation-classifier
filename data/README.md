# data/

Everything in this directory except this file is ignored by git.
Set `DATA_DIR` to point somewhere else if you keep data outside the repo.

```
data/
  raw/pl-nsa/   the JuDDGES/pl-nsa dataset as downloaded from Hugging Face, never edited
  interim/      derived from raw, reproducible with the package's commands
  processed/    frozen modelling datasets, shared with the team via Google Drive
```

This file is extended with every pipeline step: each new file gets a line saying
which command writes it and what one row is.

Rules:

- `raw/` is write-once. Re-download rather than fix in place.
- Anything in `processed/` that the team shares must be reproducible from `raw/`
  with a script in `src/nsa_cassation/` and must carry a content hash in its name
  or sidecar file so everyone can verify they have the same version.
