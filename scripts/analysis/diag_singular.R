# Diagnostic only (does not enter any decision): variance components of every simplification
# level of one P1 / S1 / NATIVE / W1 job whose registered fits were singular, so the report can
# say which random-effect term is at the boundary.
# Usage: Rscript scripts/analysis/diag_singular.R <run_dir> <job_index> <out.json>
args <- commandArgs(trailingOnly = TRUE)
here <- dirname(normalizePath(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))))
source(file.path(here, "glmm_lib.R"))
run <- args[1]; idx <- as.integer(args[2])
job <- fromJSON(readLines(file.path(run, "jobs.jsonl"), encoding = "UTF-8")[idx + 1])
fit <- fromJSON(file.path(run, job$out), simplifyVector = FALSE)
d <- fread(file.path(run, job$rows), encoding = "UTF-8",
           colClasses = list(character = intersect(c("speaker", "L1", "word", "token", "pos",
                                                     "mclass", "scen", "age_group", "gender"),
                                                   names(fread(file.path(run, job$rows), nrows = 0)))))
for (v in intersect(c("nph", "logf", "acc", "rate"), names(d))) d[[v]] <- as.numeric(scale(d[[v]]))
d <- as.data.frame(d)
for (v in intersect(c("speaker", "L1", "word", "token", "pos", "mclass", "scen", "age_group",
                      "gender"), names(d))) d[[v]] <- factor(d[[v]])
out <- list(key = job$key, model = job$model, contrast = job$contrast, variant = job$variant,
            note = "diagnostic only; the registered decision uses the fit JSON", levels = list())
if (job$model %in% c("P1", "S1")) {
  tok <- if ("token" %in% names(d)) d$token else NULL
  if (!is.null(tok)) {
    s <- tapply(d$y, tok, sum); n <- tapply(d$y, tok, length)
    out$token_rows <- list(n_tokens = length(s), mean_rows = mean(n), share_all0 = mean(s == 0),
                           share_exactly1 = mean(s == 1), share_all1 = mean(s == n))
  }
}
for (a in fit$attempts) {
  f <- as.formula(paste(fit$fixed, "+", a$re))
  m <- tryCatch(suppressWarnings(suppressMessages(eval(bquote(glmer(.(f), data = d,
         family = binomial, nAGQ = 1, control = CTRL))))), error = function(e) e)
  if (inherits(m, "error")) { out$levels[[length(out$levels) + 1]] <- list(level = a$level,
                                                                            error = conditionMessage(m)); next }
  vc <- as.data.frame(VarCorr(m))
  out$levels[[length(out$levels) + 1]] <- list(level = a$level, re = a$re,
    singular = isSingular(m, tol = SING_TOL), theta = unname(getME(m, "theta")),
    sd = lapply(seq_len(nrow(vc)), function(i) list(grp = vc$grp[i], var1 = vc$var1[i],
                                                     var2 = vc$var2[i], sdcor = vc$sdcor[i])))
}
out$provenance <- prov_block(job)
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, null = "null", na = "null", pretty = TRUE),
           args[3], useBytes = TRUE)
