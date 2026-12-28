# Public input data

| File or folder | Contents | Source |
|---|---|---|
| `danish_abm/data/oxcgrt/` | Government response indicators for Denmark | Oxford COVID-19 Government Response Tracker (Hale et al. 2021), CC BY 4.0 |
| `danish_abm/data/google_mobility/` | Mobility by type of place, Denmark | [Google COVID-19 Community Mobility Reports](https://www.google.com/covid19/mobility/) |
| `danish_abm/data/prem_et_al_2021/` | Contact matrices for Denmark by setting | Prem et al. 2021, *PLoS Comput Biol* 17:e1009098, CC BY 4.0 |
| `wfh_trial/data/ssi_ground_truth/` | Daily tests, positive tests, admissions and deaths, national and municipal | [Statens Serum Institut](https://www.ssi.dk) surveillance data |
| `wfh_trial/data/municipality_strata_2020Q4.csv` | Population and randomization stratum of the 98 municipalities | Statistics Denmark, table [FOLK1A](https://www.statbank.dk/FOLK1A) |
| `wfh_trial/data/eligible_occupations*.csv` | Occupations that can be done from home | Teleworkability index of Sostero et al. 2023, with the exclusions listed in the SI Appendix |
| `wfh_trial/epidemia/output/` | Daily infections and reproduction number | Estimated in this study with the R package `epidemia` |

`wfh_trial/contacts/fit_structural_q.py`, used for calibration only, also reads age matrices of transmission pairs by setting from Curran-Sebastian et al. 2026 ([medRxiv](https://doi.org/10.64898/2026.01.08.26343683)). Download them from the [authors' repository](https://github.com/JCurran-Sebastian/Danish_Transmission_NPIs_Cov19/tree/main/age_matrices) into `wfh_trial/contacts/observed_matrices/`.
