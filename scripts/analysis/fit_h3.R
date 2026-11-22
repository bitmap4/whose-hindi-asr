# H3 exploratory model (prereg §8 as amended by prereg/amendment-01.md): estimates only, no test.
#   glmer(counterpart ~ G * system + (1 | speaker) + (1 | form), family = binomial)
# system = whisper-large-v3 vs lahaja-m3-ctc (reference level), non-native speakers.
# Same fitting procedure as glmm_lib.R (Laplace, bobyqa, singular / convergence checks); if the
# fit fails, the estimates are still written with the failure reason (exploratory).
# Usage: Rscript scripts/analysis/fit_h3.R <model_rows.csv> <out.json>
args <- commandArgs(trailingOnly = TRUE)
here <- dirname(normalizePath(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))))
source(file.path(here, "glmm_lib.R"))
d <- fread(args[1], encoding = "UTF-8", colClasses = list(character = c("speaker", "form", "L1",
                                                                         "system", "site")))
d <- as.data.frame(d)
d$system <- relevel(factor(d$system), ref = "lahaja-m3-ctc")
d$speaker <- factor(d$speaker); d$form <- factor(d$form)
r <- fit_proc(counterpart ~ G * system + (1 | speaker) + (1 | form), d)
res <- list(model = "H3", formula = r$formula, n_rows = nrow(d), fit_ok = r$ok, reason = r$reason,
            share = aggregate(counterpart ~ G + system, data = d, FUN = mean))
m <- r$model
if (!is.null(m)) {
  fe <- fixef(m); se <- sqrt(diag(as.matrix(vcov(m))))
  res$coef <- lapply(names(fe), function(k) list(term = k, beta = unname(fe[k]), se = unname(se[k]),
                                                ci = unname(fe[k] + c(-1, 1) * qnorm(0.975) * se[k]),
                                                or = exp(unname(fe[k]))))
  res$varcorr <- varcorr_list(m); res$singular <- isSingular(m, tol = SING_TOL)
}
res$provenance <- prov_block(list(key = "H3", rows = args[1]))
writeLines(toJSON(res, auto_unbox = TRUE, digits = NA, null = "null", na = "null", pretty = TRUE,
                  force = TRUE), args[2], useBytes = TRUE)
cat("wrote", args[2], "\n")
