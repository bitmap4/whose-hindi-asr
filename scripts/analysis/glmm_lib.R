# Fitting rules of prereg §5.5 and the tests of §5.2–§5.6 (W4). Sourced by fit_job.R.
#
# fit_proc():  one glmer fit, Laplace (nAGQ = 1), bobyqa, maxfun 2e5. Convergence: lme4's own
#              gradient check (max of min(|scaled grad|, |grad|)) <= 0.002; if it fails, allFit()
#              with the lme4 default optimizer set and the best log-likelihood among converged
#              optimizers. A fit fails if it does not converge or isSingular(m, tol = 1e-4).
# fit_levels(): the §5.5 simplification order; the full and the null model are fitted with the
#              same random effects and the same procedure; the first level where both fit is used.
#              LRT statistic max(0, 2 (l1 - l0)); one-sided p by the sign of the coefficient.
suppressPackageStartupMessages({
  library(lme4); library(data.table); library(jsonlite)
})

CTRL <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
GRAD_TOL <- 0.002
SING_TOL <- 1e-4
PERM_MAX <- 50000L

max_grad <- function(m) {
  d <- m@optinfo$derivs
  if (is.null(d) || is.null(d$gradient)) return(NA_real_)
  sc <- tryCatch(with(d, solve(chol(Hessian), gradient)), error = function(e) NULL)
  if (is.null(sc)) return(Inf)  # lme4: "unable to evaluate scaled gradient" -> not converged
  max(pmin(abs(sc), abs(d$gradient)))
}

fit_proc <- function(formula, data) {
  t0 <- Sys.time()
  info <- list(formula = paste(deparse(formula, width.cutoff = 500L), collapse = " "))
  # the formula is embedded in the call so that allFit()/update() can refit it
  cl <- bquote(glmer(.(formula), data = data, family = binomial, nAGQ = 1, control = CTRL))
  m <- tryCatch(suppressWarnings(suppressMessages(eval(cl))), error = function(e) e)
  if (inherits(m, "error")) {
    return(c(info, list(ok = FALSE, reason = paste("error:", conditionMessage(m)),
                        secs = as.numeric(difftime(Sys.time(), t0, units = "secs")))))
  }
  g <- max_grad(m); opt <- "bobyqa"; allfit <- FALSE
  if (isSingular(m, tol = SING_TOL)) {
    # singular: the fit fails whatever the optimizer (lme4 skips the derivatives here)
    return(c(info, list(ok = FALSE, reason = "singular", singular = TRUE, maxgrad = g,
                        optimizer = opt, allfit = FALSE, model = m,
                        loglik = as.numeric(logLik(m)),
                        secs = as.numeric(difftime(Sys.time(), t0, units = "secs")))))
  }
  if (!is.finite(g) || g > GRAD_TOL) {
    allfit <- TRUE
    af <- tryCatch(suppressWarnings(suppressMessages(
      allFit(m, data = data, verbose = FALSE, maxfun = 2e5))), error = function(e) NULL)
    best <- NULL; best_ll <- -Inf; best_nm <- NA_character_; tried <- list()
    if (!is.null(af)) for (nm in names(af)) {
      mm <- af[[nm]]
      if (inherits(mm, "error") || !inherits(mm, "merMod")) { tried[[nm]] <- NA; next }
      gg <- max_grad(mm); tried[[nm]] <- gg
      if (is.finite(gg) && gg <= GRAD_TOL && as.numeric(logLik(mm)) > best_ll) {
        best <- mm; best_ll <- as.numeric(logLik(mm)); best_nm <- nm
      }
    }
    info$allfit_maxgrad <- tried
    if (is.null(best)) {
      return(c(info, list(ok = FALSE, reason = "no convergence (allFit)", maxgrad = g,
                          allfit = TRUE, model = m,
                          secs = as.numeric(difftime(Sys.time(), t0, units = "secs")))))
    }
    m <- best; g <- max_grad(m); opt <- best_nm
  }
  sing <- isSingular(m, tol = SING_TOL)
  c(info, list(ok = !sing, reason = if (sing) "singular" else "", singular = sing,
               maxgrad = g, optimizer = opt, allfit = allfit, model = m,
               loglik = as.numeric(logLik(m)),
               secs = as.numeric(difftime(Sys.time(), t0, units = "secs"))))
}

strip_model <- function(r) { r$model <- NULL; r }

# levels: list of list(level = <int>, re = "<random-effects string>")
# drop_term: fixed term removed for the null model (NULL: no null, no test)
fit_levels <- function(fixed, levels, data, drop_term = NULL) {
  attempts <- list()
  for (lv in levels) {
    f1 <- as.formula(paste(fixed, "+", lv$re))
    r1 <- fit_proc(f1, data)
    a <- list(level = lv$level, re = lv$re, full = strip_model(r1))
    if (!r1$ok) { attempts[[length(attempts) + 1]] <- a; next }
    if (is.null(drop_term)) {
      attempts[[length(attempts) + 1]] <- a
      return(list(ok = TRUE, level = lv$level, re = lv$re, m1 = r1$model, m0 = NULL,
                  attempts = attempts))
    }
    f0 <- update(f1, as.formula(paste(". ~ . -", drop_term)))
    r0 <- fit_proc(f0, data)
    a$null <- strip_model(r0)
    attempts[[length(attempts) + 1]] <- a
    if (!r0$ok) next
    return(list(ok = TRUE, level = lv$level, re = lv$re, m1 = r1$model, m0 = r0$model,
                attempts = attempts))
  }
  list(ok = FALSE, attempts = attempts)
}

lrt <- function(m1, m0, term) {
  b <- unname(fixef(m1)[term])
  l1 <- as.numeric(logLik(m1)); l0 <- as.numeric(logLik(m0))
  chi <- max(0, 2 * (l1 - l0))
  p2 <- pchisq(chi, 1, lower.tail = FALSE)
  list(beta = b, ll1 = l1, ll0 = l0, chisq = chi, p_lrt_two = p2,
       p_one = if (b > 0) p2 / 2 else 1 - p2 / 2)
}

wald <- function(m, term) {
  b <- unname(fixef(m)[term]); se <- sqrt(unname(diag(vcov(m)))[match(term, names(fixef(m)))])
  list(beta = b, se = se, z = b / se, ci = c(b - qnorm(0.975) * se, b + qnorm(0.975) * se))
}

profile_ci <- function(m, term) {
  idx <- length(getME(m, "theta")) + match(term, names(fixef(m)))
  pr <- tryCatch(suppressWarnings(profile(m, which = idx, signames = FALSE)),
                 error = function(e) e)
  if (!inherits(pr, "error")) {
    ci <- tryCatch(suppressWarnings(confint(pr, level = 0.95)), error = function(e) NULL)
    if (!is.null(ci) && term %in% rownames(ci) && all(is.finite(ci[term, ]))) {
      return(list(ci = unname(ci[term, ]), method = "profile"))
    }
  }
  list(ci = wald(m, term)$ci, method = "Wald (profile failed)",
       error = if (inherits(pr, "error")) conditionMessage(pr) else "non-finite profile limit")
}

varcorr_list <- function(m) {
  vc <- as.data.frame(VarCorr(m))
  lapply(seq_len(nrow(vc)), function(i) as.list(vc[i, ]))
}

# model-implied probabilities of the T x L cells: population level (random effects 0),
# averaged over the analysed rows with T and L set
cell_probs <- function(m, d, tname = "T", lname = "L") {
  out <- list()
  for (t in 0:1) for (l in 0:1) {
    nd <- d; nd[[tname]] <- t; nd[[lname]] <- l
    out[[sprintf("%s%d_%s%d", tname, t, lname, l)]] <-
      mean(predict(m, newdata = nd, re.form = NA, type = "response"))
  }
  out
}

# ---------------------------------------------------------------------------------------------
# L1 slopes and the L1 permutation (prereg §5.2) / specificity (§5.6)
# ---------------------------------------------------------------------------------------------
l1_slopes <- function(m, tname = "T") {
  fe <- fixef(m); V <- vcov(m); nms <- names(fe)
  lv <- levels(m@frame$L1)
  out <- data.table(L1 = lv, b = NA_real_, se = NA_real_)
  for (i in seq_along(lv)) {
    w <- setNames(numeric(length(fe)), nms); w[tname] <- 1
    int <- paste0(tname, ":L1", lv[i])
    if (i > 1) {
      if (!int %in% nms) next  # dropped (rank deficient)
      w[int] <- 1
    }
    out$b[i] <- sum(w * fe); out$se[i] <- sqrt(as.numeric(t(w) %*% as.matrix(V) %*% w))
  }
  out
}

perm_p <- function(b, lack, seed) {
  # b: named slopes of the L1s with status lack or have; lack: names of the lacking L1s
  n <- length(b); k <- length(lack)
  s_obs <- mean(b[lack]) - mean(b[setdiff(names(b), lack)])
  N <- choose(n, k); tot <- sum(b); eps <- 1e-12
  if (N <= PERM_MAX) {
    cb <- combn(n, k)
    sc <- colSums(matrix(b[cb], nrow = k))
    s <- sc / k - (tot - sc) / (n - k)
    p <- mean(s >= s_obs - eps); method <- "enumeration"; nn <- ncol(cb); pmin <- 1 / nn
  } else {
    set.seed(seed)
    s <- vapply(seq_len(PERM_MAX), function(i) {
      j <- sample.int(n, k); mean(b[j]) - mean(b[-j])
    }, numeric(1))
    p <- (1 + sum(s >= s_obs - eps)) / (1 + PERM_MAX); method <- "random"; nn <- PERM_MAX
    pmin <- 1 / (1 + PERM_MAX)
  }
  list(S_obs = s_obs, p_perm = p, n_assignments = nn, method = method, min_p = pmin,
       n_L1 = n, n_lack = k)
}

specificity <- function(b, spec_status) {
  out <- list()
  for (cc in names(spec_status)) {
    st <- unlist(spec_status[[cc]])
    st <- st[names(st) %in% names(b)]
    lk <- names(st)[st == "lack"]; hv <- names(st)[st == "have"]
    out[[cc]] <- if (length(lk) && length(hv)) mean(b[lk]) - mean(b[hv]) else NA_real_
  }
  out
}

prov_block <- function(job) {
  gp <- if (file.exists(".git_prov.json")) fromJSON(".git_prov.json") else
    list(sha = Sys.getenv("SALPROJ_GIT_SHA", NA))
  pk <- c("lme4", "Matrix", "data.table", "jsonlite", "survival", "minqa", "nloptr", "optimx",
          "dfoptim")
  list(date_utc = format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC"), git = gp,
       R = R.version.string, host = Sys.info()[["nodename"]],
       packages = setNames(lapply(pk, function(p)
         tryCatch(as.character(packageVersion(p)), error = function(e) "not installed")), pk),
       job = job$key, rows = job$rows)
}
