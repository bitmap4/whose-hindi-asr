"""Pre-registered analysis (workstream W4): row tables, model jobs, collection.

Spec: ``prereg/preregistration.md`` at tag ``prereg-v1`` (binding). Docs:
``docs/analysis.md``. Model fitting is in R (``scripts/analysis/*.R``) on Ada.

Modules
-------
``provenance``  decode-lock check, git SHA / tags, package versions
``meta``        speakers, L_s codings, covariates (log f_w, eng, belt, region)
``extract``     one alignment pass per (system, reference, options): utterance,
                token and phone tables
``build``       model row tables (P1, S1, O1, W1, D1, native, placebo, R*),
                H2 tables, the R job list and the row-count summary
``collect``     Holm, gate, robustness, specificity; result tables
``simulate``    fake decodes from the LAHAJA reference (validation only)
``h3``          H3 site tables and aligned words (automatic, exploratory)
``descriptives`` O3 tag shares, confusions, nukta check (exploratory)
"""

from __future__ import annotations

PRIMARY_SYSTEM = "indicconformer-600m-ctc"
SYSTEMS = (
    "indicconformer-600m-ctc",
    "indicconformer-600m-rnnt",
    "whisper-large-v3",
    "mms-1b-all",
)
REPLICATION_SYSTEM = "mms-1b-all"  # "robust" needs beta3 > 0 here too (prereg §1, §6.1)

CONFIRMATORY = ("CORONAL_NE", "BREATHY", "VLEN")  # K = 3 (prereg §3)
CANDIDATES = ("CORONAL_NE", "BREATHY", "SIB_SH", "FLAP", "VLEN", "SCHWA_FINAL")
# exploratory phone-level contrasts with P1 (prereg §12); VOICING and V_B have no lacking L1
EXPLORATORY_P1 = ("SIB_SH", "FLAP", "Z", "F", "NASAL_LEX", "SIB_S", "ASP", "VOICING", "V_B",
                  "DENT_RETRO", "AFFRIC")
PHONE_CONTRASTS = CONFIRMATORY + EXPLORATORY_P1
O1_DROP_IF_LACK = ("SIB_SH", "FLAP")  # non-confirmatory candidate targets (R2-6)
PLACEBO = "PLACEBO_KM"  # targets {k, m} (prereg §5.6)
PLACEBO_TARGETS = ("k", "m")

SEED = 2026
ALPHA = 0.05
PERM_MAX = 50_000
VIEWS = ("no_single_vowel", "exact", "fuzzy")
NATIVE_L1 = "hin"
URDU = "urd"
BODO = "brx"
