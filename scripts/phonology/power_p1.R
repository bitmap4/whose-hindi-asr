# Power of the P1 test (prereg §5.2, §6.3) by simulation on the real reference composition.
# No ASR output: token errors and phone errors are simulated.
#
# Generative model (prereg §6.3):
#   token error   e_t ~ Bern(plogis(qlogis(0.15) + u_s + a_l)),  u_s ~ N(0, 0.5^2), a_l ~ N(0, 0.3^2)
#   phone error   y_tj ~ Bern(plogis(qlogis(0.30) + w_t + v_w + c_s + c_l + b_l T + log(OR) T L))
#                 in erroneous tokens; w_t ~ N(0, 0.5^2) token, b_l ~ N(0, 0.3^2) L1 slope (review
#                 spec); added by W2 so that every fitted variance exists: v_w ~ N(0, 0.3^2) word,
#                 c_s ~ N(0, 0.3^2) speaker, c_l ~ N(0, 0.2^2) L1 intercepts at phone level
#   SCHWA_FINAL   y_t ~ Bern(plogis(qlogis(0.10) + v_w + c_s + c_l + b_l T + log(OR) T L)) in
#                 erroneous tokens, v_w ~ N(0, 0.5^2) word intercept
# Fitted model: P1 / s1 of the prereg with the §5.5 simplification order; LRT of T:L, one-sided.
# Estimation: nAGQ = 0 (PIRLS only) to make 200 fits per contrast feasible; the analysis itself
# uses the Laplace approximation (nAGQ = 1).
#
# Usage: Rscript power_p1.R <table_dir> <contrast> <n_sim> <chunk> <out_csv> [log_or]
suppressPackageStartupMessages({library(lme4); library(data.table)})

args <- commandArgs(trailingOnly = TRUE)
tdir <- args[1]; cid <- args[2]; nsim <- as.integer(args[3]); chunk <- as.integer(args[4])
out <- args[5]; log_or <- if (length(args) >= 6) as.numeric(args[6]) else log(2)

toks <- fread(file.path(tdir, "tokens.csv.gz"), encoding = "UTF-8",
              colClasses = list(character = c("speaker", "l1", "scen", "word", "schwa_role")))
st <- fread(file.path(tdir, "status.csv"))[contrast == cid]
lack <- st[status == "lack", l1_code]; have <- st[status == "have", l1_code]
toks <- toks[l1 %in% c(lack, have)]
toks[, L := as.integer(l1 %in% lack)]
word_level <- cid == "SCHWA_FINAL"
if (word_level) {
  rows_all <- toks[schwa_role %in% c("T", "C")]
  rows_all[, T := as.integer(schwa_role == "T")]
} else {
  ph <- fread(file.path(tdir, "phones.csv.gz"), encoding = "UTF-8")[contrast == cid]
  rows_all <- merge(ph, toks[, .(tok, speaker, l1, L, word, scen)], by = "tok")
  rows_all[, T := as.integer(role == "T")]
}
spk <- unique(toks$speaker); l1s <- unique(toks$l1)
ctrl <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))

ok_fit <- function(m) {
  msgs <- m@optinfo$conv$lme4$messages
  !isSingular(m) && is.null(msgs)
}

fit_pair <- function(d) {
  # prereg §5.5 order: full; no correlations; no word intercept (phone level); no T slope by
  # speaker; no T slope by L1 (then the prereg uses p_perm only; here the LRT p is kept and
  # the level is recorded)
  if (word_level) {
    fixed <- "y ~ T * L + nph + logf + scen"
    re <- list("(1 | word) + (1 + T | speaker) + (1 + T | L1)",
               "(1 | word) + (1 + T || speaker) + (1 + T || L1)",
               "(1 | word) + (1 | speaker) + (1 + T || L1)",
               "(1 | word) + (1 | speaker) + (1 | L1)")
  } else {
    fixed <- if (length(unique(d$mclass)) > 1) "y ~ T * L + pos * L + mclass + scen" else
      "y ~ T * L + pos * L + scen"
    re <- list("(1 | word) + (1 | tok) + (1 + T | speaker) + (1 + T | L1)",
               "(1 | word) + (1 | tok) + (1 + T || speaker) + (1 + T || L1)",
               "(1 | tok) + (1 + T || speaker) + (1 + T || L1)",
               "(1 | tok) + (1 | speaker) + (1 + T || L1)",
               "(1 | tok) + (1 | speaker) + (1 | L1)")
  }
  for (k in seq_along(re)) {
    f1 <- as.formula(paste(fixed, "+", re[[k]]))
    m1 <- tryCatch(suppressWarnings(glmer(f1, data = d, family = binomial, control = ctrl,
                                          nAGQ = 0)),
                   error = function(e) NULL)
    if (is.null(m1) || !ok_fit(m1)) next
    m0 <- tryCatch(suppressWarnings(update(m1, . ~ . - T:L)), error = function(e) NULL)
    if (is.null(m0)) next
    b <- fixef(m1)[["T:L"]]
    chi <- max(0, 2 * (as.numeric(logLik(m1)) - as.numeric(logLik(m0))))
    p2 <- pchisq(chi, 1, lower.tail = FALSE)
    p1 <- if (b > 0) p2 / 2 else 1 - p2 / 2
    return(list(beta = b, p_one = p1, level = k))
  }
  list(beta = NA_real_, p_one = NA_real_, level = NA_integer_)
}

res <- vector("list", nsim)
for (i in seq_len(nsim)) {
  set.seed(2026L * 1000L + chunk * 100L + i)
  u_s <- setNames(rnorm(length(spk), 0, 0.5), spk)
  a_l <- setNames(rnorm(length(l1s), 0, 0.3), l1s)
  b_l <- setNames(rnorm(length(l1s), 0, 0.3), l1s)
  c_s <- setNames(rnorm(length(spk), 0, 0.3), spk)
  c_l <- setNames(rnorm(length(l1s), 0, 0.2), l1s)
  e <- rbinom(nrow(toks), 1, plogis(qlogis(0.15) + u_s[toks$speaker] + a_l[toks$l1]))
  err_tok <- toks$tok[e == 1]
  d <- rows_all[tok %in% err_tok]
  if (word_level) {
    v_w <- rnorm(length(unique(d$word)), 0, 0.5); names(v_w) <- unique(d$word)
    eta <- qlogis(0.10) + v_w[d$word] + c_s[d$speaker] + c_l[d$l1] + b_l[d$l1] * d$T +
      log_or * d$T * d$L
  } else {
    w_t <- rnorm(length(err_tok), 0, 0.5); names(w_t) <- err_tok
    v_w <- rnorm(length(unique(d$word)), 0, 0.3); names(v_w) <- unique(d$word)
    eta <- qlogis(0.30) + w_t[as.character(d$tok)] + v_w[d$word] + c_s[d$speaker] +
      c_l[d$l1] + b_l[d$l1] * d$T + log_or * d$T * d$L
  }
  d[, y := rbinom(.N, 1, plogis(eta))]
  d[, L1 := l1]
  t0 <- Sys.time()
  r <- fit_pair(d)
  res[[i]] <- data.table(contrast = cid, chunk = chunk, sim = i, log_or = log_or,
                         n_rows = nrow(d), n_T_lack = d[T == 1 & L == 1, .N],
                         beta = r$beta, p_one = r$p_one, re_level = r$level,
                         secs = as.numeric(difftime(Sys.time(), t0, units = "secs")))
  print(res[[i]])
}
fwrite(rbindlist(res), out)
