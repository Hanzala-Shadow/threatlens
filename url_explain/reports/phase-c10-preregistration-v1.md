# Phase C.10 follow-up preregistration

## Question

Does increasing benign HTTP coverage in calibration improve false-warning control on new historical development sources while preserving phishing recall? The score function is the saved C.9 hybrid mixture. This experiment changes only the composition of benign calibration.

## Data and allocation

Use the [Common Crawl URL Index](https://commoncrawl.org/url-index) as the URL sampling frame and use archived captures to confirm provenance. Start with a publisher roster spanning public institutions, documentation, retail, and news. Independently review archive evidence of publisher ownership, page purpose, and redirects at observation time. Require two reviewers blinded to scores. Exclude disagreements, missing evidence, sensitive or session-bearing query URLs, and any URL that requires visiting a live site to adjudicate. A crawl record or successful HTTP response alone supplies no benign label.

Pin crawl IDs and dates, the Public Suffix List version, publisher roster, review instructions, and input hashes before scoring. Exclude normalized URL, equivalent URL, and registrable-domain overlap with historical fitting and inspected development inputs. Use deterministic seeded allocation at the domain-group level. Keep calibration and new development evaluation mutually domain-disjoint and place development evaluation in a later observation window. The prospective final evaluation stays sealed.

Draw both calibration arms from the same earlier reviewed pool, with 36,152 benign URLs per arm. Hold capture-window, publisher-sector, route, query-presence, and URL-length bin totals fixed. Use the C.10 URL length bins. Include 3,615 query-bearing deep links in each arm. Arm A contains 155 HTTP URLs, matching the historical calibration count. Arm B contains 10,846 HTTP URLs, a 30% diagnostic stress condition. Swap 10,691 HTTPS URLs for HTTP URLs within the same bins, assigning swaps proportionally to eligible bin totals by largest remainder. Prefer publisher-domain matches and document domain concentration. Use the same rows outside the swaps. If the matched counts or independent review cannot be achieved, mark the experiment inconclusive before scoring. The scheme mix is an explicit research condition rather than a production prevalence estimate.

Before scores are read, lock at least two later mixed-label development cohorts from distinct acquisition channels, with independently adjudicated phishing and benign labels and both classes represented per cohort. Record class-specific acquisition channels and provenance. Require at least 10,000 benign domain groups in each cohort for the primary comparison and treat the 0.01% results as descriptive regardless. Evaluate representativeness by publishing the structural cell counts, label flow, and rejected counts. A review pool selected from known publishers estimates performance for that population.

## Analysis and advancement

For each arm, derive cutoffs from calibration negatives only with the C.9 conservative inclusive-score and tie rule. Allow at most 36 warnings for the primary 0.1% budget and at most three for the secondary 0.01% budget. Report all frozen scores' recall and realized false-warning counts and rates by new development cohort, plus HTTP/HTTPS, root/deep, and query/no-query slices. Report per-cohort partial ROC AUC through 0.1% FPR once because the score function is shared. Obtain paired 95% intervals by resampling evaluation registrable domains jointly across arms with 2,000 draws and seed 42. Report intervals conditional on the fitted cutoffs and report absolute warning counts alongside rates.

Advance B only if its observed false-warning rate is at most 0.1% in every new development cohort and the paired 95% lower bound for the difference in worst-source recall, B minus A, exceeds −2 percentage points. If A already meets the warning cap everywhere, also require B's observed worst-source recall to exceed A's. Treat unsupported strata or an inadequate evaluation design as inconclusive. Advancement licenses additional research evaluation only.

No fitting or score-based cohort selection is part of this preregistration.
