LALONDE STUDY DATA
==================

SOURCE
------
Rajeev Dehejia's NSW data page, hosted by NBER:
https://users.nber.org/~rdehejia/nswdata2.html

The eight .dta files (Stata format) are unmodified copies from that page.
Checked 2026-12-01: all eight are identical to the NBER downloads.


FILES
-----
Experimental data (randomized treated and control groups)

nsw.dta             722 rows (297 treated, 425 control)
                    National Supported Work (NSW) Demonstration, male
                    sample used by LaLonde (1986). Has no 1974 earnings
                    (re74).

nsw_dw.dta          445 rows (185 treated, 260 control)
                    Dehejia & Wahba subset of nsw.dta for which 1974
                    earnings are available.

Observational comparison groups (no treated rows; treat = 0 throughout)

CPS-SSA = Current Population Survey - Social Security Administration File

cps_controls.dta    15,992 rows. CPS-SSA-1
                    Males in the CPS-SSA sample, excluding those over 55.

cps_controls2.dta   2,369 rows. CPS-SSA-2
                    CPS-SSA-1 men not working when surveyed in March 1976.

cps_controls3.dta   429 rows. CPS-SSA-3
                    CPS-SSA-1 men unemployed in 1976 whose 1975 income was
                    below the poverty level.

PSID = Panel Study of Income Dynamics

psid_controls.dta   2,490 rows. PSID-1
                    Men who were household heads continuously from 1975
                    through 1978, under 55, and not retired in 1975.

psid_controls2.dta  253 rows. PSID-2
                    PSID-1 men not working when surveyed in spring 1976.

psid_controls3.dta  128 rows. PSID-3
                    PSID-1 men not working when surveyed in either spring
                    1975 or spring 1976.

Notes
- Comparison-group definitions are from LaLonde (1986), notes to Table 3.
- NBER notes that cps_controls2 and cps_controls3 are very similar to, but
  not exactly the same as, LaLonde's original subsets.
- Some row counts differ from LaLonde's Table 3, which reports 2,493 for
  PSID-1, 1,283 for CPS-SSA-2 and 305 for CPS-SSA-3.


VARIABLES
---------
data_id     sample label
treat       1 = treated, 0 = not treated
age         age in years
education   years of schooling
black       1 = Black, 0 = otherwise
hispanic    1 = Hispanic, 0 = otherwise
married     1 = married, 0 = otherwise
nodegree    1 = no high school degree, 0 = otherwise
re74        earnings in 1974 (not in nsw.dta)
re75        earnings in 1975
re78        earnings in 1978 (the outcome)


LICENSE
-------
NBER page: "These data are distributed for attributable non-commercial use
(CC by NC)." The repository's MIT license does not apply to these files.


PLEASE CITE
-----------
LaLonde, Robert (1986). "Evaluating the Econometric Evaluations of Training
  Programs." American Economic Review, 76, 604-620.

Dehejia, Rajeev, and Sadek Wahba (1999). "Causal Effects in Non-Experimental
  Studies: Reevaluating the Evaluation of Training Programs." Journal of the
  American Statistical Association, 94(448), 1053-1062.

Dehejia, Rajeev, and Sadek Wahba (2002). "Propensity Score Matching Methods
  for Non-Experimental Causal Studies." Review of Economics and Statistics,
  84, 151-161.
