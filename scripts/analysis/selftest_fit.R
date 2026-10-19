# Self-test of fit_job.R on synthetic row tables with known effects (no LAHAJA data).
# Usage (Ada, inside a Slurm job): Rscript scripts/analysis/selftest_fit.R <tmp_run_dir> [job keys]
# Checks that every model type runs to the end and that a planted T x L effect is recovered.
suppressPackageStartupMessages({library(data.table); library(jsonlite)})
run <- commandArgs(trailingOnly = TRUE)[1]
dir.create(file.path(run, "rows"), recursive = TRUE, showWarnings = FALSE)
here <- dirname(normalizePath(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))))
set.seed(1)
l1s <- sprintf("l%02d", 1:16); lack <- l1s[1:6]
spk <- data.table(speaker = sprintf("s%03d", 1:96), L1 = rep(l1s, each = 6))
spk[, L := as.integer(L1 %in% lack)]
u_s <- setNames(rnorm(96, 0, 0.4), spk$speaker); a_l <- setNames(rnorm(16, 0, 0.3), l1s)
b_l <- setNames(rnorm(16, 0, 0.2), l1s); c_s <- setNames(rnorm(96, 0, 0.2), spk$speaker)
words <- sprintf("w%03d", 1:300); v_w <- setNames(rnorm(300, 0, 0.4), words)
rows <- list(); k <- 0
for (s in seq_len(nrow(spk))) for (t in 1:40) {
  k <- k + 1; w <- sample(words, 1); n <- sample(3:6, 1)
  rows[[k]] <- data.table(token = paste0("t", k), speaker = spk$speaker[s], L1 = spk$L1[s],
                          L = spk$L[s], word = w, T = rbinom(n, 1, 0.35),
                          pos = c("initial", rep("medial", n - 2), "final"),
                          mclass = sample(c("stop", "nasal", "fricative"), n, TRUE),
                          scen = sample(c("Read", "Extempore"), 1), w_t = rnorm(1, 0, 0.4))
}
d <- rbindlist(rows)
eta <- qlogis(0.3) + d$w_t + v_w[d$word] + u_s[d$speaker] + a_l[d$L1] +
  (0.3 + b_l[d$L1] + c_s[d$speaker]) * d$T + log(3) * d$T * d$L
d[, y := rbinom(.N, 1, plogis(eta))]
p1 <- d[, .(y, T, L, pos, mclass, scen, word, token, speaker, L1)]
fwrite(p1, file.path(run, "rows/p1.csv"))
fwrite(p1[L1 %in% l1s[1:16]][, .(y, T = T, pos, mclass, scen, word, token, speaker)],
       file.path(run, "rows/native.csv"))
s1 <- unique(d, by = "token")[, .(y = rbinom(.N, 1, plogis(qlogis(0.1) + log(3) * T * L)), T, L,
                                   nph = sample(2:8, .N, TRUE), logf = rnorm(.N, 8, 2), scen,
                                   word, speaker, L1)]
fwrite(s1, file.path(run, "rows/s1.csv"))
d[, phone := paste0(mclass, T)]
cell <- unique(d[, .(phone, L1)])[, u_c := rnorm(.N, 0, 0.4)]
d <- merge(d, cell, by = c("phone", "L1"))
d[, y_o := rbinom(.N, 1, plogis(qlogis(0.3) + w_t + v_w[word] + u_s[speaker] + a_l[L1] + u_c +
                                  0.7 * T * L))]
o1 <- d[, .(y = y_o, X = T * L, phone, pos, scen, word, token, speaker, L1)]
fwrite(o1, file.path(run, "rows/o1.csv"))
tk <- unique(d, by = "token")[, nph := sample(2:8, .N, TRUE)]
xw <- setNames(rnorm(300, 0, 0.5), words); cs <- setNames(rnorm(96, 0, 0.3), spk$speaker)
ns <- setNames(rnorm(96, 0, 0.1), spk$speaker); cl <- setNames(rnorm(16, 0, 0.3), l1s)
tk[, e := rbinom(.N, 1, plogis(-1.5 + u_s[speaker] + a_l[L1] + xw[word] + (cs[speaker] + cl[L1]) * T +
                               ns[speaker] * (nph - 5) + 0.8 * T * L))]
w1 <- tk[, .(e, C = T, L, nph, logf = rnorm(.N, 8, 2),
                                   eng = rbinom(.N, 1, 0.1), scen, acc = rnorm(.N),
                                   rate = rnorm(.N, 4, 0.5), age_group = sample(c("18-30", "30-45"), .N, TRUE),
                                   gender = sample(c("Male", "Female"), .N, TRUE), belt = 0L,
                                   word, speaker, L1)]
w1[, acc := rnorm(1), by = speaker]  # acc is a speaker-level covariate
fwrite(w1, file.path(run, "rows/w1.csv"))
d1 <- d[T == 1 & y == 1, .(z = rbinom(.N, 1, plogis(-0.5 + u_s[speaker] + a_l[L1] + 1.5 * L)),
                           L, pos, speaker, L1)]
fwrite(d1, file.path(run, "rows/d1.csv"))
st <- setNames(as.list(ifelse(l1s %in% lack, "lack", "have")), l1s)
prof <- setNames(lapply(l1s, function(l) list(CORONAL_NE = st[[l]], BREATHY = "have",
                                              VLEN = "have", SIB_SH = "have", FLAP = "have")), l1s)
member <- list(stop1 = list("CORONAL_NE"), nasal1 = list("CORONAL_NE"), fricative1 = list("CORONAL_NE"))
jobs <- list(
  list(key = "p1", model = "P1", contrast = "CORONAL_NE", variant = "selftest", rows = "rows/p1.csv",
       out = "fits/p1.json", seed = 2026, has_mclass = TRUE, has_scen = TRUE, L_kind = "binary",
       perm = TRUE, profile_ci = TRUE,
       spec_status = list(CORONAL_NE = st, BREATHY = setNames(as.list(rev(unlist(st))), l1s))),
  list(key = "s1", model = "S1", contrast = "SCHWA_FINAL", variant = "selftest", rows = "rows/s1.csv",
       out = "fits/s1.json", seed = 2026, has_scen = TRUE, L_kind = "binary", perm = TRUE,
       profile_ci = FALSE),
  list(key = "o1", model = "O1", contrast = "OMNIBUS", variant = "selftest", rows = "rows/o1.csv",
       out = "fits/o1.json", seed = 2026, has_scen = TRUE, perm = TRUE, n_perm = 2000,
       profiles = prof, member = member),
  list(key = "w1", model = "W1", contrast = "CORONAL_NE", variant = "selftest", rows = "rows/w1.csv",
       out = "fits/w1.json", seed = 2026, has_scen = TRUE),
  list(key = "d1", model = "D1", contrast = "CORONAL_NE", variant = "selftest", rows = "rows/d1.csv",
       out = "fits/d1.json", seed = 2026, profile_ci = TRUE),
  list(key = "native", model = "NATIVE", contrast = "CORONAL_NE", variant = "selftest",
       rows = "rows/native.csv", out = "fits/native.json", seed = 2026, has_mclass = TRUE,
       has_scen = TRUE),
  list(key = "clogit", model = "CLOGIT", contrast = "CORONAL_NE", variant = "selftest",
       rows = "rows/p1.csv", out = "fits/clogit.json", seed = 2026, has_mclass = TRUE))
con <- file(file.path(run, "jobs.jsonl"), "w", encoding = "UTF-8")
for (i in seq_along(jobs)) writeLines(toJSON(c(list(index = i - 1), jobs[[i]]), auto_unbox = TRUE), con)
close(con)
fmt <- function(x) if (is.null(x) || !length(x)) "NA" else paste(signif(unlist(x), 3), collapse = ",")
only <- if (length(commandArgs(trailingOnly = TRUE)) > 1) commandArgs(trailingOnly = TRUE)[-1] else NULL
for (i in seq_along(jobs)) {
  if (!is.null(only) && !jobs[[i]]$key %in% only) next
  system2(file.path(R.home("bin"), "Rscript"), c(file.path(here, "fit_job.R"), run, i - 1))
  r <- fromJSON(file.path(run, jobs[[i]]$out))
  cat(sprintf("%-7s ok=%s level=%s beta=%s p_one=%s ci=%s perm_p=%s spec=%s\n", jobs[[i]]$model,
              r$fit_ok, fmt(r$level), fmt(r$beta), fmt(r$p_one), fmt(r$ci), fmt(r$perm$p_perm),
              fmt(r$perm$specificity)))
}
