# H2 (prereg §7): L1 error rate vs phonological distance, family and region; sourced by
# fit_job.R. Weighted least squares on the L1 table (weight = eligible tokens); leave-one-L1-out
# RMSE (primary; an L1 whose family or region level is absent from the training fold is
# predicted by M0), AICc (secondary); robustness variants of §7.
suppressPackageStartupMessages(library(lme4))

aicc <- function(m) {
  k <- m$rank + 1; n <- length(m$residuals)
  AIC(m) + 2 * k * (k + 1) / (n - k - 1)
}

h2_set <- function(dat, dcol, extra = NULL) {
  dat <- as.data.frame(dat)
  dat$d <- dat[[dcol]]
  ctrl <- c("read_share", "mean_logf", "eng_share", extra)
  rhs <- list(M0 = ctrl, M_D = c(ctrl, "d"), M_F = c(ctrl, "family"), M_R = c(ctrl, "region"))
  fml <- lapply(rhs, function(r) as.formula(paste("y ~", paste(r, collapse = " + "))))
  fits <- lapply(fml, function(f) lm(f, data = dat, weights = n_tokens))
  n <- nrow(dat)
  pred <- matrix(NA_real_, n, length(fml), dimnames = list(dat$l1, names(fml)))
  fallback <- matrix(FALSE, n, length(fml), dimnames = list(dat$l1, names(fml)))
  for (i in seq_len(n)) {
    tr <- dat[-i, ]; te <- dat[i, , drop = FALSE]
    m0 <- lm(fml$M0, data = tr, weights = n_tokens)
    for (nm in names(fml)) {
      fac <- intersect(c("family", "region"), rhs[[nm]])
      absent <- length(fac) && !all(vapply(fac, function(v) te[[v]] %in% tr[[v]], TRUE))
      if (absent) {
        pred[i, nm] <- predict(m0, te); fallback[i, nm] <- TRUE
      } else {
        m <- lm(fml[[nm]], data = tr, weights = n_tokens)
        pred[i, nm] <- suppressWarnings(predict(m, te))
      }
    }
  }
  rmse <- apply(pred, 2, function(p) sqrt(mean((dat$y - p)^2)))
  md <- fits$M_D; cf <- summary(md)$coefficients
  ci <- confint(md)["d", ]
  slope <- list(beta = cf["d", "Estimate"], se = cf["d", "Std. Error"], t = cf["d", "t value"],
                p_two = cf["d", "Pr(>|t|)"], df = md$df.residual, ci = unname(ci))
  sp <- suppressWarnings(cor.test(dat$d, dat$rate, method = "spearman", exact = !anyDuplicated(dat$d)))
  list(n_L1 = n, dcol = dcol, slope_d = slope,
       lolo_rmse = as.list(rmse), aicc = lapply(fits, aicc),
       supported = isTRUE(slope$beta > 0 && slope$ci[1] > 0 &&
                          rmse[["M_D"]] < rmse[["M_F"]] && rmse[["M_D"]] < rmse[["M_R"]]),
       spearman = list(rho = unname(sp$estimate), p_two = sp$p.value),
       lolo_pred = lapply(seq_len(n), function(i) c(list(l1 = dat$l1[i], y = dat$y[i]),
                                                     as.list(pred[i, ]),
                                                     fallback = list(as.list(fallback[i, ])))),
       coef = lapply(fits, function(m) as.list(coef(m))))
}

fit_h2 <- function(run, job) {
  l1 <- fread(file.path(run, job$rows), encoding = "UTF-8")
  sp <- fread(file.path(run, job$speaker_rows), encoding = "UTF-8",
              colClasses = list(character = c("speaker", "l1")))
  nn <- l1[native == 0]
  res <- list(key = job$key, model = "H2", contrast = "", variant = "primary")
  res$primary <- h2_set(nn, "d_contrast_graded_candidates")
  res$supported <- res$primary$supported
  rob <- list()
  rob$without_bodo <- h2_set(nn[l1 != job$bodo], "d_contrast_graded_candidates")
  rob$without_urdu <- h2_set(nn[l1 != job$urdu], "d_contrast_graded_candidates")
  rob$d_tested <- h2_set(nn, "d_contrast_graded_tested")
  rob$d_jaccard_inventory <- h2_set(nn, "d_jaccard_inventory")
  rob$d_feature_hindi_to_l1 <- h2_set(nn, "d_feature_hindi_to_l1")
  rob$d_mechanical <- h2_set(nn, "d_contrast_mechanical_tested")
  rob$with_native <- h2_set(l1, "d_contrast_graded_candidates", extra = "native")
  res$robustness <- rob
  # speaker-level LMM (non-native speakers), LRT for d
  s <- as.data.frame(sp[l1 != job$native])
  s$read_share <- s$read_share; s$age_group <- factor(s$age_group); s$gender <- factor(s$gender)
  m1 <- lmer(y ~ d + read_share + age_group + gender + (1 | l1), data = s, REML = FALSE)
  m0 <- update(m1, . ~ . - d)
  chi <- max(0, 2 * (as.numeric(logLik(m1)) - as.numeric(logLik(m0))))
  b <- fixef(m1)[["d"]]; p2 <- pchisq(chi, 1, lower.tail = FALSE)
  res$speaker_lmm <- list(beta = b, se = sqrt(vcov(m1)["d", "d"]), chisq = chi, p_lrt_two = p2,
                          p_one = if (b > 0) p2 / 2 else 1 - p2 / 2, n_speakers = nrow(s),
                          singular = isSingular(m1), y_zero_adjusted = s$y_zero_adjusted[1])
  res$fit_ok <- TRUE
  res$l1_table <- lapply(seq_len(nrow(l1)), function(i) as.list(l1[i]))
  res
}
