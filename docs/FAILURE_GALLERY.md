# Failure gallery and example selection

The checked-in gallery below was regenerated from the historical Phase 09 v1 raw episode and trace CSVs with `python -m rewind.study.release_prepare failure-gallery`. It is not from the interrupted v2 run. The deterministic rule selects the first completed disturbed scripted-baseline (`A`) failure; if none exists, it shows the first completed disturbed baseline case and labels its outcome truthfully. The plot shows measured cube height for matched A/B/D episodes when those traces exist. It is actual simulated motion, not a model rollout or a physical-camera recording.

![Recorded Phase 09 v1 failure gallery](assets/failure-gallery-phase09-v1.svg)

The JSON replay contains the selected matched episode's recorded public state paths, requested/applied actions, disturbance-active marker, score/skill annotations and elapsed seconds. It contains no hidden states for policy use; the evaluator's contact labels are only used to stratify one-step error metrics. Do not pick a different seed or crop after viewing the outcome without documenting the change.

On a development `smoke` run the gallery is explicitly a development demonstration, not a held-out failure example. The report's condition-specific counts and paired results are the benchmark evidence; this curated single scene is illustrative only. Missing B/D traces, e.g. due to a technical failure, remain absent and are not imputed.

For the frozen Phase 09 v1 pilot, the deterministic rule selected `evaluation-1000003:familiar_disturbed`: scripted baseline A failed the final study-success rule, with matched A/B/D traces saved in `artifacts/runs/20261226T123607-be4d4f76253e480ab03e41dad42e715c/failure-gallery.svg` and `example-replay.json`. This selected clip illustrates one case and does not replace the full assigned-episode table. The v2 test cohort was partially opened and its 1,447 attempted rows are not used in this gallery or as a complete study result.