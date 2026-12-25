# When does the second gravitational-wave alert improve sky coverage?

[简体中文](README.zh-CN.md) · [Physics index](../../README.md) · [Full results](reported-output.txt) · [Analysis code](verify_gw04.py)

**At 4 square degrees, the second alert improved expected coverage under all four later sky maps in six of eight events.** We had required at least seven. If we expand the search area to 40 square degrees, all eight events pass. That second comparison was a planned sensitivity check. The primary hypothesis failed.

![Each cell is a paired difference in percentage points. At 4 square degrees S250830m lost on all four solutions and S251103f lost on XPNR. All differences were positive at 40 square degrees.](alerts.svg)

The [earlier case study](../AlertSkyCoverage/README.md) found a striking gain for S250830bp. We excluded it here. **S250830m**, the first row, is a different event on the same day. For that event, even the most generous boundary allowance for the second alert on XPHM gives at most 0.345353% coverage. The first alert covers at least 0.348010%.

## How the test works

For each event, take its first two preliminary notices. Rank the sky by the probability density in the first map (AMPLFI) and repeat with the second map (BAYESTAR), issued 274–277 seconds later. Each ranking gets the same area. Score each chosen region by how much probability it contains in a later GWTC-6.0 map. The region may be disconnected. At the cutoff, give every point tied in density the same chance of selection.

For each of four catalog solutions, subtract the first score from the second. Take the **smallest paired change** per event. This preserves the comparison within each solution. For S251103f, three gains coexist with a drop from 1.069273% to 1.002939% on XPNR.

| Criterion fixed in advance | Primary · 4 deg² | Sensitivity · 40 deg² |
| --- | ---: | ---: |
| At least seven events have all four changes above zero | **6/8 · failed** | 8/8 |
| The mean of the event minima stays positive after dropping any one event | 8/8 | 8/8 |
| Mean of the eight minima, percentage points | +0.426034 | +3.844828 |

Both criteria were required. At 4 deg² the means after a single exclusion range from +0.218982 to +0.496875 percentage points. Rounding the input masses cannot change the event count. At 40 deg² all 32 changes are positive in expectation. Conservative bounds also establish 31 gains regardless of how ties are resolved. For S251021u on SEOB the bounds overlap.

**Limits.** The four solutions use the same event data. XPHM, XPNR and SEOB use Bilby with IMRPhenomXPHM SpinTaylor, IMRPhenomXPNR and SEOBNRv5PHM respectively. RIFT uses SEOBNRv5PHM. The eight selected pairs cannot establish a general success rate. Actual visibility, telescope footprints, fading and detection outcomes are outside this comparison. The map inputs and methods can change between notices. This test cannot isolate an algorithm effect or determine whether observers should wait.

## Inspect the sample and replay the comparison

The [screening table](cohort.tsv) lists 31 GWTC-6.0 sky-map events from 1 August 2025 through the end of O4c after excluding S250830bp. We matched each catalog name to a unique [GraceDB event](https://gracedb.ligo.org/api/v2/superevents/?query=2025-08-01..2025-11-19%20ADVOK) within two seconds, converting GPS time to UTC using the 18-second offset for this period. Eight file lists included a versioned AMPLFI map. All eight had both required preliminary notices. The [UTC timeline](notices.txt) lists the versions in those notices, including BAYESTAR version 1 for [S250904br](https://gcn.nasa.gov/circulars/41692).

Run `python3 verify_gw04.py` with Python 3.12 and the supplied [79 density bands](GW04.txt). This uses only the standard library. The [reported output](reported-output.txt) preserves the numbers with display indentation normalized.

To rebuild the input, copy [sources.py](sources.py), [cohort_input.py](cohort_input.py), [extract_bands.py](extract_bands.py), [cohort.tsv](cohort.tsv) and [source-sha256.txt](source-sha256.txt) to a scratch directory with Python 3.12 and Astropy 8.0.3. Keep the original packet for comparison.

```sh
python3 sources.py
python3 cohort_input.py
```

This checks 16 XML notices, 16 alert FITS files and the [LIGO–Virgo–KAGRA sky-map archive](https://zenodo.org/records/24406113) (about 248 MB, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The extractor aligns nested HEALPix pixels at order 12 and integrates mass in disjoint bands. Each mass is rounded to units of one trillionth. Only the two tested area boundaries are preserved. See the [catalog](https://arxiv.org/abs/2612.23563) and [methods](https://arxiv.org/abs/2612.29074).

Gemini analysed the supplied bands. We checked source hashes, rebuilt the input and verified the delivered code digest. The reported results await independent replication. [Package checksums](SHA256SUMS)
