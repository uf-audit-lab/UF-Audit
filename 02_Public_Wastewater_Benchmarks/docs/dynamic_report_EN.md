# Dynamic-membrane recorded-head extension

## Source and methods text

The public dynamic-membrane dataset of Rodríguez Medina, Morgan Sagastume and Noyola (2026; Mendeley Data, version 1, DOI: [10.17632/v6b6kf6pch.1](https://data.mendeley.com/datasets/v6b6kf6pch/1), CC BY 4.0) was analysed separately from the two original UF systems. All 67 pressure files were downloaded or recovered from a verified cache and matched the repository SHA-256 values. Columns 3 and 5 represent the sludge-assisted and no-sludge control configurations. Values were retained as recorded water-column pressure in cm H₂O because the repository's complete conversion to TMP was not unambiguous. Unlabelled columns were not interpreted as flow. The records describe a self-forming dynamic-membrane experiment; the exact influent source, operating-event mapping and physical equivalence to the original UF pressure channels remain unverified.

After source and data-quality inspection, the supplemental rules were frozen on 8 November 2026 at 06:46:42 UTC, before new forecast errors were calculated. This was a dated retrospective amendment, not prospective preregistration. Consecutive observations had to be exactly one minute apart; gaps were not filled. The first 53 calendar dates (6 August–27 September 2024) and last 14 (28 September–11 October) defined earlier and later reporting periods. No history or target crossed their boundary. Each issued forecast required 31 finite values at t−30,…,t; both targets shared 30 finite future values at t+1,…,t+30. Persistence, HMean10 and HMean30 used P(t), the latest 10 values and latest 30 values, respectively. No model was fitted.

Scores were calculated on common support, separately by configuration, target and period. Origin-equal errors weight each origin equally; calendar-day-equal errors first average within the date of issuance and then across nonempty dates. Day-equal RMSE takes the square root after averaging daily MSEs. All-period results combine the period-bounded windows. Finite negative and extreme values were retained. The single control diagnostic required all 31 historical values to be nonnegative; future negative values remained eligible. This is a signal-defined subset, not a verified operating state. Calendar dates are neither verified filtration episodes nor independent experimental replicates. No inferential intervals were calculated.

## Coverage and audit results

The files contain 95,510 unique minute timestamps, from 6 August 2024 00:00 to 11 October 11:07, without duplicate timestamps or nonfinite numeric cells. There are 47 clock gaps, corresponding to 198 missing minutes, and 48 natural continuous blocks (49 after period separation). The control contains 26,944 negative values; its most frequent value, −1.8502, occurs 18,367 times. Its longest exact-value plateau contains 4,424 consecutive identical minute readings (4,423 minutes between endpoints). These are numerical findings, not established shutdown or cleaning labels.

| Support, shared by Point30/FMean30 and all three rules | Earlier issued / scored / days | Later issued / scored / days | All issued / scored / days |
|---|---:|---:|---:|
| Sludge-assisted, full | 75,248 / 74,340 / 53 | 19,112 / 18,992 / 14 | 94,360 / 93,332 / 67 |
| Control, full | 75,248 / 74,340 / 53 | 19,112 / 18,992 / 14 | 94,360 / 93,332 / 67 |
| Control, nonnegative history | 61,264 / 60,416 / 47 | 5,693 / 5,663 / 5 | 66,957 / 66,079 / 52 |

Days in this table are nonempty scoring dates. Full support contains 638–1,440 scored origins per date; the diagnostic contains 297–1,440 per nonempty date, with zero support on other observed dates. The diagnostic retains 189 origins with at least one negative future value, including 162 negative Point30 endpoints. Therefore it does not remove difficult futures retrospectively.

## Forecast results and interpretation

Full-channel Point30 MAE is shown as **origin-equal / day-equal**, in recorded cm H₂O. The three candidates share support within every row.

| Configuration | Period | Persistence | HMean10 | HMean30 |
|---|---|---:|---:|---:|
| Sludge-assisted | Earlier | 0.646110 / 0.643313 | 0.648843 / 0.646243 | 0.674240 / 0.672369 |
| Sludge-assisted | Later | 1.554078 / 1.648042 | 1.477274 / 1.540199 | 1.559101 / 1.623086 |
| Sludge-assisted | All | 0.830871 / 0.853256 | 0.817419 / 0.833040 | 0.854299 / 0.871027 |
| Control | Earlier | 4.267336 / 4.310805 | 3.659899 / 3.691338 | 3.744079 / 3.775329 |
| Control | Later | 1.135181 / 1.086971 | 1.164460 / 1.115059 | 1.222189 / 1.171231 |
| Control | All | 3.629978 / 3.637168 | 3.152105 / 3.153011 | 3.230903 / 3.231189 |

For both targets, the full sludge-assisted channel favors Persistence earlier and HMean10 later; the full control shows the reverse temporal change in the best rule. Point30 in the later sludge-assisted period changes the order of Persistence and HMean30 between the two weighting schemes, while HMean10 remains first. Thus the new source does not establish that day weighting always changes the best method. Across all periods, HMean10 has the lowest full-channel MAE for both targets and configurations. For FMean30 its origin/day MAEs are 0.507609/0.511214 in the sludge-assisted channel and 1.492870/1.487403 in the control.

The nonnegative-history control diagnostic does not replace full-channel results. Its earlier FMean30 favors HMean30, whereas the full earlier control favors HMean10. Across all diagnostic dates, HMean10 has lower FMean30 MAE than HMean30 by only 0.0006810284154824 cm H₂O under origin weighting; this is not an exact tie. Its later support is only five dates. The diagnostic also shows a loss-specific difference: for earlier Point30, origin-equal RMSE favors HMean30 (8.392349) over HMean10 (8.407893), whereas day-equal RMSE favors HMean10 (8.351327) over HMean30 (8.369283). The same RMSE order change occurs for all diagnostic dates (8.213684 versus 8.233631 by origin; 8.128234 versus 8.138562 by day). MAE and RMSE conclusions must therefore remain distinct.

These descriptive changes extend the examination of reporting weights and periods to a separate recorded-head source. They do not validate the existing UF learning models, establish a membrane mechanism, or show operating benefit. Raw-pressure sign/plateau meanings, exact influent identity and event labels remain unresolved, and calendar-day weighting must not be presented as replication of the original complete-episode estimand.

## Reproducibility and attribution

`results/fixed_rule_metrics.csv` contains all 54 channel/subset × period × target × rule rows, both MAEs and RMSEs, full-precision differences, ranks and relative MAE gains against Persistence. `daily_error_sufficient_statistics.csv` contains 1,116 daily rows; `coverage_summary.csv` and `coverage_by_date.csv` retain emitted and excluded-window counts. Independent direct-window calculations matched all 216 numeric metric values, 2,232 daily sums and all nine coverage summaries with maximum absolute difference zero. No original file was edited.

Suggested data reference: Rodríguez Medina, A.; Morgan Sagastume, J. M.; Noyola, A. (2026). *Data for Granular sludge-assisted self-forming membrane filtration improves anaerobic effluent polishing*. Mendeley Data, V1. https://doi.org/10.17632/v6b6kf6pch.1. Data reused under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the present work adds timestamp validation, fixed-window predictions and descriptive error summaries. It does not imply endorsement by the dataset authors.
