# Annotation Guide — Punjabi News Headline Classification (UCS551)

## 1. Labeling Strategy
- **Primary label source:** Editorial section URLs from independent Punjabi news portals (ABP Punjabi, TV9 Punjabi, Punjabi Tribune, Punjabi Jagran, Jagbani, and PTC News), mapped to the **exact 6 classes** specified in `Lab Assignment-Mini Project-UCS551.pdf` (p. 5).
- **Anti-source-bias safeguard:** Each class should be collected from **at least two portals** with a balanced `source × class` mix recorded in `data/raw/source_metadata.json`.

## 2. Class Definitions
| Label | Scope / Examples | Boundary Notes |
|---|---|---|
| **Politics** | Elections, government policies, assembly/parliament debates, ministers, political parties | If about a farm-bill protest, check primary angle: party/election → Politics; crop/MSP advisory → Agriculture |
| **Sports** | Cricket, kabaddi, hockey, football, Olympics, tournaments, athletes, match results | Stadium inauguration by a politician without match/athlete focus → Politics |
| **Agriculture** | Farming, crops, MSP, irrigation, fertilizers, weather impacts on farming, dairy/livestock, mandi prices | Corporate agribusiness earnings/stocks → Business; crop/farmer advisory → Agriculture |
| **Entertainment** | Punjabi/Hindi/international cinema, music, singers, actors, film releases, awards, TV/OTT | Sports celebrity movies focus on film → Entertainment |
| **Business** | Economy, markets, banking, inflation, startups, trade, corporate news, gold/fuel prices, budgets | Macro farm subsidy announcements without market angle → Agriculture or Politics |
| **Education** | Schools, universities, board/competitive exams, results, scholarships, recruitment, study abroad | Pure political criticism of education minister with no exam/school policy → Politics |

## 3. Manual Spot-Check Results (Completed on `data/raw/spot_check_100.csv`, `SEED = 42`)
1. Sampled **100 random headlines** stratified across all 6 classes (`Politics`: 17, `Sports`: 17, `Agriculture`: 16, `Entertainment`: 16, `Business`: 17, `Education`: 17).
2. Manually verified each headline against the class definitions above:
   - **Total reviewed:** `100 / 100` (recorded row-by-row in `data/raw/spot_check_100.csv`)
   - **Strict agreement (`yes`):** **`93 / 100` (`93%`)**
   - **Borderline cross-domain/editorial (`borderline`):** **`5 / 100` (`5%`)**
   - **Broad agreement (`yes` + `borderline`):** **`98 / 100` (`98%`)**
   - **Clear mislabels / off-topic (`no`):** **`2 / 100` (`2%`)**
   - **Per-class breakdown (adds to 100 exactly):**
     - `Politics`: `13 yes`, `3 borderline`, `1 no` *(off-topic: `pn_00224` building collapse; borderline: `pn_00143` dunki/US policy, `pn_00518` celebrity/religious visit, `pn_00031` MLA action on fertilizer prices vs. Agriculture)*
     - `Sports`: `15 yes`, `2 borderline` *(cricketer personal life: `pn_00695`, `pn_00990`)*
     - `Agriculture`: `16 yes` *(cleanest topic purity alongside Business & Entertainment)*
     - `Entertainment`: `16 yes` *(includes celebrity crime/threat headlines, typical of entertainment beats)*
     - `Business`: `17 yes` *(flagged `jagbani` social-share suffix `Facebook Tumblr Linkedin Twitter` — 6 rows total in raw CSV)*
     - `Education`: `16 yes`, `1 no` *(mislabel: `pn_03235` PM personal secretary appointment placed in Education)*
   - **Key preprocessing actions identified for Phase 2:**
     1. Strip trailing `| ABP Sanjha` and `| ...` pipe-delimited channel/keyword tags (`349` rows contain `|`, `166` contain `| ABP`).
     2. Strip publisher mentions (`TV9`, `TV9 ਭਾਰਤਵਰਸ਼`, `ABP Sanjha`, `ਪੰਜਾਬੀ ਟ੍ਰਿਬਿਊਨ`, `ਜਗਬਾਣੀ`, `PTC News`) and `jagbani` social-share suffixes (`Facebook Tumblr Linkedin Twitter`, `6` rows).
     3. Deduplicate the `1` punctuation-stripped duplicate headline in Phase 2 (`3` normalized duplicates removed after tag/stopword cleaning).
     4. Cleanly document and test the **`content_type` / source confound**: `Politics` is `98.3%` `abp_punjabi` (`590/600`) and `96.5%` `video` (`579/600`) vs. `0.0%` `video` in the other 5 classes — evaluate accuracy per source AND per `content_type` in Phase 9, and compare stripping vs. keeping pipe-delimited tags!
   - **Note on raw CSV:** `data/raw/punjabi_news_raw.csv` is kept strictly unmodified per assignment requirements; all text cleaning happens in Phase 2 (`data/processed/`).

## 4. Ethics & Compliance
- Publicly available news headlines only (no user comments, names of private individuals, or PII).
- `robots.txt` checked prior to fetching each portal; results logged in `source_metadata.json`.
- Polite rate limiting (1–2 seconds delay between requests) and descriptive User-Agent header.
- Source URLs retained for attribution; site names stripped from headline text prior to modeling.
