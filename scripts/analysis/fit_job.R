# Fit one job of <run>/jobs.jsonl (built by `python -m salproj.analysis build`).
# Usage (from the run directory's parent is not required; paths are relative to <run>):
#   Rscript scripts/analysis/fit_job.R <run_dir> <job_index>
# Writes <run>/<job$out> (JSON). Models: P1, S1, O1, W1, D1, NATIVE, CLOGIT, H2.
args <- commandArgs(trailingOnly = TRUE)
run <- normalizePath(args[1]); idx <- as.integer(args[2])
here <- dirname(normalizePath(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))))
source(file.path(here, "glmm_lib.R"))

lines <- readLines(file.path(run, "jobs.jsonl"), encoding = "UTF-8")
job <- fromJSON(lines[idx + 1], simplifyVector = TRUE)
stopifnot(job$index == idx)
# POST-HOC (deviations.csv D28): W4_POSTHOC_NO_TOKEN=1 removes (1 | token) from every level of
# P1 and O1, keeps all other terms and the §5.5 order, writes to fits_posthoc_no_token/
posthoc <- Sys.getenv("W4_POSTHOC_NO_TOKEN") == "1"
if (posthoc) { job$out <- sub("^fits/", "fits_posthoc_no_token/", job$out); job$profile_ci <- FALSE }
notok <- function(lv) if (posthoc) lapply(lv, function(x) { x$re <- gsub("(1 | token) + ", "", x$re,
                                                                        fixed = TRUE); x }) else lv
out_path <- file.path(run, job$out)
dir.create(dirname(out_path), showWarnings = FALSE, recursive = TRUE)
cat(sprintf("job %d %s model=%s contrast=%s variant=%s\n", idx, job$key, job$model,
            job$contrast, job$variant))
t_start <- Sys.time()

if (job$model == "H2") {
  source(file.path(here, "fit_h2.R"))
  res <- fit_h2(run, job)
} else {
  d <- fread(file.path(run, job$rows), encoding = "UTF-8",
             colClasses = list(character = intersect(
               c("speaker", "L1", "word", "token", "phone", "pos", "mclass", "scen",
                 "age_group", "gender"),
               names(fread(file.path(run, job$rows), nrows = 0)))))
  for (v in intersect(c("nph", "logf", "acc", "rate", "sev"), names(d))) {
    d[[paste0(v, "_raw")]] <- d[[v]]
    d[[v]] <- as.numeric(scale(d[[v]]))  # z-scored over the analysed rows (prereg §5.1)
  }
  for (v in intersect(c("speaker", "L1", "word", "token", "phone", "pos", "mclass", "scen",
                        "age_group", "gender"), names(d))) d[[v]] <- factor(d[[v]])
  d <- as.data.frame(d)
  res <- list(key = job$key, model = job$model, contrast = job$contrast, variant = job$variant,
              n_rows = nrow(d))
  has_mclass <- isTRUE(job$has_mclass) && "mclass" %in% names(d) && nlevels(d$mclass) > 1
  has_scen <- isTRUE(job$has_scen) && "scen" %in% names(d) && nlevels(d$scen) > 1
  add <- function(...) paste(c(...), collapse = " + ")

  if (job$model %in% c("P1", "S1")) {
    if (job$model == "P1") {
      fixed <- add("y ~ T * L", "pos * L", if (has_mclass) "mclass", if (has_scen) "scen",
                   job$extra_fixed)  # extra_fixed: post-hoc covariates only (deviations.csv)
      levels <- list(
        list(level = 1, re = "(1 | word) + (1 | token) + (1 + T | speaker) + (1 + T | L1)"),
        list(level = 2, re = "(1 | word) + (1 | token) + (1 + T || speaker) + (1 + T || L1)"),
        list(level = 3, re = "(1 | token) + (1 + T || speaker) + (1 + T || L1)"),
        list(level = 4, re = "(1 | token) + (1 | speaker) + (1 + T || L1)"),
        list(level = 5, re = "(1 | token) + (1 | speaker) + (1 | L1)"))
    } else {  # s1, §5.2.1: step (2) skipped
      fixed <- add("y ~ T * L", "nph * L", "logf", if (has_scen) "scen")
      levels <- list(
        list(level = 1, re = "(1 | word) + (1 + T | speaker) + (1 + T | L1)"),
        list(level = 2, re = "(1 | word) + (1 + T || speaker) + (1 + T || L1)"),
        list(level = 4, re = "(1 | word) + (1 | speaker) + (1 + T || L1)"),
        list(level = 5, re = "(1 | word) + (1 | speaker) + (1 | L1)"))
    }
    res$fixed <- fixed; levels <- notok(levels)
    f <- fit_levels(fixed, levels, d, "T:L")
    res$attempts <- f$attempts; res$fit_ok <- f$ok
    if (f$ok) {
      res$level <- f$level; res$re <- f$re
      res <- c(res, lrt(f$m1, f$m0, "T:L"))
      w <- wald(f$m1, "T:L"); res$se <- w$se; res$z <- w$z; res$ci_wald <- w$ci
      if (isTRUE(job$profile_ci)) {
        pc <- profile_ci(f$m1, "T:L"); res$ci <- pc$ci; res$ci_method <- pc$method
        if (!is.null(pc$error)) res$ci_error <- pc$error
      } else { res$ci <- w$ci; res$ci_method <- "Wald" }
      if (job$L_kind != "continuous") res$cell_probs <- cell_probs(f$m1, d)
      res$fixef <- as.list(fixef(f$m1)); res$varcorr <- varcorr_list(f$m1)
    }
    if (isTRUE(job$perm)) {
      # L1 permutation model (prereg §5.2); the §5.5 order without the L1 step
      if (job$model == "P1") {
        pfixed <- add("y ~ T * L1", "pos", if (has_mclass) "mclass", if (has_scen) "scen")
        plev <- list(
          list(level = 1, re = "(1 | word) + (1 | token) + (1 + T | speaker)"),
          list(level = 2, re = "(1 | word) + (1 | token) + (1 + T || speaker)"),
          list(level = 3, re = "(1 | token) + (1 + T || speaker)"),
          list(level = 4, re = "(1 | token) + (1 | speaker)"))
      } else {
        pfixed <- add("y ~ T * L1", "nph", "logf", if (has_scen) "scen")
        plev <- list(
          list(level = 1, re = "(1 | word) + (1 + T | speaker)"),
          list(level = 2, re = "(1 | word) + (1 + T || speaker)"),
          list(level = 4, re = "(1 | word) + (1 | speaker)"))
      }
      pf <- fit_levels(pfixed, notok(plev), d, NULL)
      perm <- list(fit_ok = pf$ok, attempts = pf$attempts, fixed = pfixed)
      if (pf$ok) {
        sl <- l1_slopes(pf$m1, "T")
        perm$level <- pf$level; perm$re <- pf$re
        lk <- unique(as.character(d$L1[d$L == 1]))
        b <- setNames(sl$b, sl$L1); b <- b[is.finite(b)]
        perm <- c(perm, perm_p(b, intersect(lk, names(b)), job$seed))
        perm$per_l1 <- lapply(seq_len(nrow(sl)), function(i)
          list(L1 = sl$L1[i], b = sl$b[i], se = sl$se[i], L = mean(d$L[d$L1 == sl$L1[i]])))
        if (!is.null(job$spec_status)) perm$specificity <- specificity(b, job$spec_status)
      }
      res$perm <- perm
    }
  } else if (job$model == "NATIVE") {
    fixed <- add("y ~ T", "pos", if (has_mclass) "mclass", if (has_scen) "scen")
    levels <- list(
      list(level = 1, re = "(1 | word) + (1 | token) + (1 + T | speaker)"),
      list(level = 2, re = "(1 | word) + (1 | token) + (1 + T || speaker)"),
      list(level = 3, re = "(1 | token) + (1 + T || speaker)"),
      list(level = 4, re = "(1 | token) + (1 | speaker)"))
    f <- fit_levels(fixed, notok(levels), d, NULL)
    res$fixed <- fixed; res$attempts <- f$attempts; res$fit_ok <- f$ok
    if (f$ok) {
      res$level <- f$level; res$re <- f$re
      w <- wald(f$m1, "T"); res$beta <- w$beta; res$se <- w$se; res$ci_wald <- w$ci
      pc <- profile_ci(f$m1, "T"); res$ci <- pc$ci; res$ci_method <- pc$method
      res$fixef <- as.list(fixef(f$m1))
    }
  } else if (job$model == "O1") {
    fixed <- add("y ~ X", "phone", "pos", if (has_scen) "scen")
    levels <- list(  # step (1) has no correlations to remove; step (2) removes (1 | word)
      list(level = 1, re = "(1 | word) + (1 | token) + (1 | speaker) + (1 | L1) + (1 | phone:L1)"),
      list(level = 3, re = "(1 | token) + (1 | speaker) + (1 | L1) + (1 | phone:L1)"))
    f <- fit_levels(fixed, notok(levels), d, "X")
    res$fixed <- fixed; res$attempts <- f$attempts; res$fit_ok <- f$ok
    if (f$ok) {
      res$level <- f$level; res$re <- f$re
      res <- c(res, lrt(f$m1, f$m0, "X"))
      w <- wald(f$m1, "X"); res$se <- w$se; res$ci <- w$ci; res$ci_method <- "Wald"
      res$varcorr <- varcorr_list(f$m1)
      # profile permutation (prereg §5.3): BLUPs of phone:L1 from o0
      re0 <- ranef(f$m0)[["phone:L1"]]
      nm <- rownames(re0); cut <- regexpr(":[^:]*$", nm)
      cells <- data.table(phone = substr(nm, 1, cut - 1), L1 = substr(nm, cut + 1, nchar(nm)),
                          u = re0[, 1])
      prof <- job$profiles; member <- job$member
      l1s <- sort(names(prof)); phones <- sort(unique(cells$phone))
      conf <- c("CORONAL_NE", "BREATHY", "VLEN"); noncand <- c("SIB_SH", "FLAP")
      Xm <- matrix(0L, length(phones), length(l1s)); Em <- matrix(FALSE, length(phones), length(l1s))
      for (i in seq_along(phones)) for (j in seq_along(l1s)) {
        mem <- unlist(member[[phones[i]]]); st <- unlist(prof[[l1s[j]]])
        Xm[i, j] <- as.integer(any(st[intersect(mem, conf)] == "lack"))
        Em[i, j] <- any(st[intersect(mem, conf)] == "tie") ||
          any(st[intersect(mem, noncand)] == "lack")
      }
      ci_ <- match(cells$phone, phones); cj <- match(cells$L1, l1s)
      stat <- function(perm) {
        x <- Xm[cbind(ci_, perm[cj])]; e <- Em[cbind(ci_, perm[cj])]
        u1 <- cells$u[!e & x == 1]; u0 <- cells$u[!e & x == 0]
        if (!length(u1) || !length(u0)) return(NA_real_)
        mean(u1) - mean(u0)
      }
      s_obs <- stat(seq_along(l1s))
      set.seed(job$seed)
      nperm <- if (!is.null(job$n_perm)) job$n_perm else PERM_MAX
      s <- vapply(seq_len(nperm), function(i) stat(sample.int(length(l1s))), numeric(1))
      res$perm <- list(S_obs = s_obs, n_perm = nperm, n_na = sum(is.na(s)),
                       p_perm = (1 + sum(s >= s_obs - 1e-12, na.rm = TRUE)) / (1 + nperm),
                       min_p = 1 / (1 + nperm), n_cells = nrow(cells),
                       cell_rule = paste("cell X = 1 iff the phone is a target (any position)",
                                         "of a confirmatory contrast the L1 lacks"))
    }
  } else if (job$model == "W1") {
    fixed <- add("e ~ C * L", "nph * L", "logf * L", "eng * L", if (has_scen) "scen * L",
                 "C * acc", "rate", "age_group", "gender", "belt")
    levels <- list(
      list(level = 1, re = "(1 + C + nph || speaker) + (1 + C | L1) + (1 + L | word)"),
      list(level = 2, re = "(1 + C + nph || speaker) + (1 + C || L1) + (1 + L || word)"),
      list(level = 3, re = "(1 + C + nph || speaker) + (1 + C || L1) + (1 | word)"),
      list(level = 4, re = "(1 + nph || speaker) + (1 + C || L1) + (1 | word)"),
      list(level = 5, re = "(1 + nph || speaker) + (1 | L1) + (1 | word)"))
    f <- fit_levels(fixed, levels, d, "C:L")
    res$fixed <- fixed; res$attempts <- f$attempts; res$fit_ok <- f$ok
    if (f$ok) {
      res$level <- f$level; res$re <- f$re
      res <- c(res, lrt(f$m1, f$m0, "C:L"))
      w <- wald(f$m1, "C:L"); res$se <- w$se; res$ci <- w$ci; res$ci_method <- "Wald"
      res$fixef <- as.list(fixef(f$m1)); res$varcorr <- varcorr_list(f$m1)
    }
  } else if (job$model == "D1") {
    fixed <- if (nlevels(d$pos) > 1) "z ~ L + pos" else "z ~ L"
    levels <- list(list(level = 1, re = "(1 | speaker) + (1 | L1)"))
    f <- fit_levels(fixed, levels, d, "L")
    res$fixed <- fixed; res$attempts <- f$attempts; res$fit_ok <- f$ok
    if (f$ok) {
      res$level <- f$level; res$re <- f$re
      res <- c(res, lrt(f$m1, f$m0, "L"))
      w <- wald(f$m1, "L"); res$se <- w$se; res$ci_wald <- w$ci
      pc <- profile_ci(f$m1, "L"); res$ci <- pc$ci; res$ci_method <- pc$method
    }
    res$share_z <- tapply(d$z, d$L, mean)
  } else if (job$model == "CLOGIT") {
    suppressPackageStartupMessages(library(survival))
    form <- as.formula(paste("y ~", add("T", "T:L", "pos", "pos:L", if (has_mclass) "mclass",
                                         "strata(token)")))
    # robust (speaker-clustered) SE need the Efron approximation (not available for "exact")
    m <- tryCatch(clogit(form, data = d, cluster = speaker, method = "efron"),
                  error = function(e) e)
    res$formula <- paste(deparse(form, width.cutoff = 500L), collapse = " ")
    if (inherits(m, "error")) { res$fit_ok <- FALSE; res$error <- conditionMessage(m) } else {
      cf <- summary(m)$coefficients
      b <- cf["T:L", "coef"]; se <- cf["T:L", "robust se"]
      res$fit_ok <- TRUE; res$beta <- b; res$se <- se; res$z <- b / se
      res$p_one <- pnorm(b / se, lower.tail = FALSE)
      res$ci <- c(b - qnorm(0.975) * se, b + qnorm(0.975) * se); res$ci_method <- "robust Wald (Efron)"
      res$level <- NA
    }
  } else stop("unknown model ", job$model)
}
res$secs_total <- as.numeric(difftime(Sys.time(), t_start, units = "secs"))
res$provenance <- prov_block(job)
writeLines(toJSON(res, auto_unbox = TRUE, digits = NA, null = "null", na = "null",
                  pretty = TRUE, force = TRUE), out_path, useBytes = TRUE)
cat("wrote", out_path, "\n")
