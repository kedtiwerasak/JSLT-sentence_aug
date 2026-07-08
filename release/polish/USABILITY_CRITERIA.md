# Manual usability classification (YouTube-SL-25 JSL subset)

Each retrieved video was assigned one of four labels by visual inspection; only **Label 1 (usable)** videos were kept (filter file: `data/filter/<language>_new.tsv`, column `can_use == 1`; `human_number` = number of signers visible).

| Label | Description | Action |
|---|---|---|
| 0 | Unusable (>1 signer visible) | excluded |
| 1 | Usable (single signer)      | **kept** |
| 2 | Masked / no face visible    | excluded (facial expressions are grammatically meaningful in sign languages) |
| 3 | Unsure (singing, inserted pictures, non-standard visuals) | excluded |
