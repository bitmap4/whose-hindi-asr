# Paper figures (PDF) from the result tables of `python -m salproj.analysis collect`.
# Usage: Rscript scripts/analysis/figures.R <results_dir>   (base graphics only)
suppressPackageStartupMessages(library(data.table))
res <- normalizePath(commandArgs(trailingOnly = TRUE)[1])
fig <- file.path(res, "figures"); dir.create(fig, showWarnings = FALSE)
rd <- function(f) { p <- file.path(res, f); if (file.exists(p)) fread(p, encoding = "UTF-8") else NULL }
sim <- tryCatch(jsonlite::fromJSON(file.path(res, "decisions.json"))$provenance$simulated,
                error = function(e) FALSE)
tag <- if (isTRUE(sim)) " [SIMULATED DECODES]" else ""
CONF <- c("CORONAL_NE", "BREATHY", "VLEN")
col_lack <- "#B2182B"; col_have <- "#2166AC"; col_grey <- "grey40"

forest <- function(lab, est, lo, hi, main, xlab, log = TRUE, cols = "black") {
  n <- length(lab); y <- rev(seq_len(n))
  ok <- is.finite(est)
  xr <- range(c(lo[ok], hi[ok], est[ok]), na.rm = TRUE)
  if (log) xr <- range(c(xr, 1)) else xr <- range(c(xr, 0))
  par(mar = c(4, 12, 3, 1))
  plot(est, y, xlim = xr, ylim = c(0.5, n + 0.5), yaxt = "n", pch = 19, col = cols,
       log = if (log) "x" else "", xlab = xlab, ylab = "", main = main, cex.main = 0.9)
  segments(lo, y, hi, y, col = cols)
  abline(v = if (log) 1 else 0, lty = 2, col = "grey60")
  axis(2, at = y, labels = lab, las = 1, cex.axis = 0.75)
}

# 1. atlas: exp(beta3) with 95 % CI, primary system
at <- rd("h1_atlas.csv")
if (!is.null(at) && nrow(at)) {
  at <- at[status == "ok"]
  at[, lab := paste0(contrast, ifelse(confirmatory, " *", ""))]
  pdf(file.path(fig, "fig_h1_atlas.pdf"), width = 6, height = 0.3 * nrow(at) + 1.5)
  forest(at$lab, at$or, at$or_lo, at$or_hi,
         paste0("P1 / s1: odds ratio of T x L (95 % CI); * confirmatory", tag),
         "exp(beta3)", cols = ifelse(at$confirmatory, "black", col_grey))
  dev.off()
}

# 2. per-L1 T slopes of the confirmatory contrasts
pl <- rd("h1_atlas_per_l1.csv")
if (!is.null(pl) && nrow(pl)) {
  pdf(file.path(fig, "fig_h1_per_l1.pdf"), width = 10, height = 4.5)
  par(mfrow = c(1, 3))
  for (c in CONF) {
    d <- pl[contrast == c & is.finite(b)][order(-b)]
    if (!nrow(d)) next
    forest(d$L1, d$b, d$b - 1.96 * d$se, d$b + 1.96 * d$se, paste0(c, tag),
           "T slope by L1 (logit)", log = FALSE, cols = ifelse(d$L == 1, col_lack, col_have))
  }
  dev.off()
}

# 3. robustness: beta3 per variant
rb <- rd("h1_robustness.csv"); cf <- rd("h1_confirmatory.csv")
if (!is.null(rb) && nrow(rb)) {
  pdf(file.path(fig, "fig_h1_robustness.pdf"), width = 12, height = 9)
  par(mfrow = c(1, 3))
  for (c in CONF) {
    d <- rb[contrast == c & status == "ok"]
    p <- at[contrast == c & is.finite(beta)]
    lab <- c(if (nrow(p)) "primary", d$variant); b <- c(p$beta, d$beta)
    lo <- c(log(p$or_lo), d$ci_lo); hi <- c(log(p$or_hi), d$ci_hi)
    if (!length(b)) { plot.new(); title(paste0(c, ": no model fits", tag)); next }
    forest(lab, b, lo, hi, paste0(c, tag), "beta3 (logit)", log = FALSE,
           cols = c("black", rep(col_grey, nrow(d))))
  }
  dev.off()
}

# 4. specificity matrix
sp <- rd("h1_specificity.csv")
if (!is.null(sp) && nrow(sp)) {
  m <- dcast(sp, target_set ~ lack_assignment, value.var = "S")
  rn <- m$target_set; mm <- as.matrix(m[, -1]); rownames(mm) <- rn
  pdf(file.path(fig, "fig_h1_specificity.pdf"), width = 6, height = 5)
  par(mar = c(8, 9, 3, 1))
  lim <- max(abs(mm), na.rm = TRUE); if (!is.finite(lim) || lim == 0) lim <- 1
  pal <- colorRampPalette(c(col_have, "white", col_lack))(41)
  image(seq_len(ncol(mm)), seq_len(nrow(mm)), t(mm), col = pal, zlim = c(-lim, lim),
        axes = FALSE, xlab = "", ylab = "", main = paste0("S(c, c'): target set x lack assignment", tag),
        cex.main = 0.8)
  axis(1, at = seq_len(ncol(mm)), labels = colnames(mm), las = 2, cex.axis = 0.7)
  axis(2, at = seq_len(nrow(mm)), labels = rownames(mm), las = 1, cex.axis = 0.7)
  for (i in seq_len(nrow(mm))) for (j in seq_len(ncol(mm)))
    if (is.finite(mm[i, j])) text(j, i, sprintf("%.2f", mm[i, j]), cex = 0.6)
  dev.off()
}

# 5. H2: distance vs L1 error rate
h2 <- rd("h2_l1_table.csv")
if (!is.null(h2) && nrow(h2)) {
  d <- h2[native == 0]
  pdf(file.path(fig, "fig_h2_distance.pdf"), width = 6, height = 5)
  plot(d$d_contrast_graded_candidates, d$y, pch = 19, cex = sqrt(d$n_tokens / median(d$n_tokens)),
       xlab = "d (mean graded L over the 6 candidates)", ylab = "log L1 error rate",
       main = paste0("H2: 18 non-native L1s", tag), cex.main = 0.9)
  text(d$d_contrast_graded_candidates, d$y, d$l1, pos = 3, cex = 0.6)
  m <- lm(y ~ d_contrast_graded_candidates + read_share + mean_logf + eng_share, data = d,
          weights = n_tokens)
  xs <- seq(min(d$d_contrast_graded_candidates), max(d$d_contrast_graded_candidates), len = 50)
  nd <- data.frame(d_contrast_graded_candidates = xs, read_share = mean(d$read_share),
                   mean_logf = mean(d$mean_logf), eng_share = mean(d$eng_share))
  lines(xs, predict(m, nd), col = col_lack)
  dev.off()
}

# 6. O3 level shares (prediction-free tagger)
o3 <- rd(file.path("descriptives", "o3_level_shares.csv"))
if (!is.null(o3) && nrow(o3)) {
  d <- o3[tagger == "tag_free"]
  m <- dcast(d, tag ~ l1, value.var = "per_token", fill = 0)
  mm <- as.matrix(m[, -1]); rownames(mm) <- m$tag
  pdf(file.path(fig, "fig_o3_level_shares.pdf"), width = 10, height = 5)
  par(mar = c(5, 4, 3, 9), xpd = TRUE)
  cols <- hcl.colors(nrow(mm), "Set 2")
  barplot(mm, col = cols, las = 2, ylab = "errors per eligible token", cex.names = 0.7,
          main = paste0("O3 levels by L1 (prediction-free tagger)", tag), cex.main = 0.9)
  legend("topright", inset = c(-0.2, 0), legend = rownames(mm), fill = cols, cex = 0.7)
  dev.off()
}
cat("figures in", fig, "\n")
