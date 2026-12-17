# Data license and attribution

Everything under `data/snapshot/` is derived from ChEMBL and is **not** covered by
this repository's MIT license.

## Source

ChEMBL, from the European Bioinformatics Institute (EMBL-EBI), retrieved through
the ChEMBL web services at `https://www.ebi.ac.uk/chembl/api/data`. The exact
release and download date are recorded in `data/snapshot/snapshot_meta.json`.

## License

The ChEMBL interface documentation states that "The ChEMBL data is made
available on a Creative Commons Attribution-Share Alike 3.0 Unported License"
(<https://chembl.gitbook.io/chembl-interface-documentation/about>).

The EMBL-EBI terms of use add that "EMBL-EBI itself places no additional
restrictions on the use or redistribution of the data available via its Data
Resources and Tools other than those provided by the original data owners"
(<https://www.ebi.ac.uk/about/terms-of-use>).

So the derived subset in `data/snapshot/` is distributed under
**CC BY-SA 3.0 Unported**: <https://creativecommons.org/licenses/by-sa/3.0/>.
Share-alike applies, which is why the data is licensed separately from the code
rather than folded into the MIT license.

## How the subset was derived

`assaybench/data/download.py` fetched activity rows for eight protein targets,
capped at 1200 rows per target, taken in ascending `activity_id` order, keeping
only rows whose standardised measurement type is IC50, Ki, Kd, EC50 or
Inhibition. Assay descriptions were truncated to 220 characters. The raw
`type`, `relation`, `value` and `units` fields were kept as deposited; nothing
was recomputed, imputed or cleaned.

## Attribution

Neither the ChEMBL about page nor the EBI terms of use supplies a ready-to-copy
attribution string; ChEMBL's about page points to its citation FAQ and to
per-release DOIs on its downloads page. If you publish work that uses this
subset, cite ChEMBL per that FAQ and record the release named in
`snapshot_meta.json`.
