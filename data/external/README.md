# External crash-game data

## `aviator_1xbet_multipliers.csv`

This file contains 320,429 multiplier records filtered from the 1XBET platform entries in the Kaggle dataset [Aviator Casino Crash Data](https://www.kaggle.com/datasets/waruingugi/aviator-crash-data) by Warui Ngugi. Kaggle lists the source license as MIT. See [`source_metadata.json`](./source_metadata.json) for the version, retrieval date, validation summary, and file hash.

Columns:

- `timestamp_utc`: round timestamp from the source, normalized to UTC.
- `multiplier`: source multiplier, retained as a decimal string.
- `source_platform`: `1xbet`.

The source also contains Bangbet records; those were excluded. Worker identifiers and room/pod details were not copied.

This dataset has no bettor counts, cashout counts, bet amounts, or total gains. It is an external Aviator dataset and has not been independently verified with the operator. Keep it separate from the OCR logger data and do not use it as if those missing fields were known. It is not automatically merged into the project’s model-training datasets.
