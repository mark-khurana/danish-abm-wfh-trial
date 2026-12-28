# Fig. 1: the model and the emulated trial (schematic, drawn on a millimetre grid).
source("figures/R/style.R")

WID <- 178; HGT <- 72
PALE <- "grey70"; BOX <- "grey95"
PT <- 7 / .pt; PTS <- 6.5 / .pt; TAGS <- 9 / .pt

p <- ggplot() + theme_void(base_family = FONT)
add <- function(...) p <<- p + list(...)
txt <- function(x, y, s, size = PT, hjust = .5, vjust = .5, col = INK, face = "plain")
  add(annotate("text", x = x, y = y, label = s, size = size, hjust = hjust, vjust = vjust, colour = col,
               fontface = face, family = FONT, lineheight = .9))
seg <- function(x, y, xend, yend, col = INK, lw = .35, lty = "solid", arr = NULL) {
  a <- list("segment", x = x, y = y, xend = xend, yend = yend, colour = col, linewidth = lw, linetype = lty,
            linejoin = "mitre", lineend = "butt")
  if (!is.null(arr)) a$arrow <- arr
  add(do.call(annotate, a))
}
circ <- function(x, y, r, col = INK, fill = "white", lty = "solid", lw = .4) {
  t <- seq(0, 2 * pi, length.out = 120)
  add(annotate("polygon", x = x + r * cos(t), y = y + r * sin(t), colour = col, fill = fill,
               linetype = lty, linewidth = lw))
}
pts <- function(x, y, col, size = 1.4) add(annotate("point", x = x, y = y, colour = col, size = size))
txt(0, HGT - 1, "A", size = TAGS, hjust = 0, vjust = 1, face = "bold")
CX <- 29; CY <- 39; RL <- 15; RC <- 27
circ(CX, CY, RC, col = MUTED, fill = NA, lty = "22", lw = .3)
txt(CX + 17, CY + RC - 3.5, "Community", size = PTS, col = MUTED, hjust = 0)
NODES <- data.frame(
  lab = c("Household", "Workplace", "School", "Neighbors", "Family"),
  ang = c(90, 25, -54, -126, 162),
  col = c(INK, BROWN, INK, INK, INK),
  lty = "solid")
for (k in seq_len(nrow(NODES))) {
  n <- NODES[k, ]; a <- n$ang * pi / 180
  x <- CX + RL * cos(a); y <- CY + RL * sin(a); r <- 4.3
  seg(CX, CY, x - r * cos(a), y - r * sin(a), col = n$col, lw = .45, lty = n$lty)
  circ(x, y, r, col = n$col, lty = n$lty)
  pts(x + c(0, -1.3, 1.3), y + c(1.1, -1, -1), n$col, size = 1.1)
  if (n$lab == "Household") txt(x + r + 1.2, y, n$lab, size = PTS, hjust = 0, face = "bold")
  else txt(x, y - r - 1, n$lab, size = PTS, col = if (n$col == PALE) MUTED else n$col, vjust = 1, face = "bold")
}
pts(CX, CY, INK, size = 3.4)
txt(CX + RL * cos(25 * pi / 180), CY + RL * sin(25 * pi / 180) - 7.9, "removed when\nworking from home",
    size = PTS - .4, col = BROWN, vjust = 1)
txt(CX, 4, "5.8 million residents of Denmark,\nlinked by register contacts", size = PTS, col = MUTED)
txt(60, HGT - 1, "B", size = TAGS, hjust = 0, vjust = 1, face = "bold")
YB0 <- 22; YB1 <- 46
IX <- c(64, 127); CXB <- c(139, 177)
add(annotate("rect", xmin = IX[1], xmax = IX[2], ymin = YB0, ymax = YB1, fill = BOX, colour = NA))
add(annotate("rect", xmin = CXB[1], xmax = CXB[2], ymin = YB0, ymax = YB1, fill = BOX, colour = NA))
txt(mean(IX), YB0 + 3, "Intervention municipality", face = "bold")
txt(mean(CXB), YB0 + 3, "Control municipality", face = "bold")
G <- data.frame(id = c("1", "2", "3", "5", "4"), x = c(75, 96, 117, 169, 152),
                col = c(BROWN, TEAL, PALE, TEAL, PALE),
                lab = c("Assigned to\nwork from home", "Could work from\nhome, not assigned", "Cannot work\nfrom home",
                        "Could work\nfrom home", "Cannot work\nfrom home"))
for (k in seq_len(nrow(G))) {
  g <- G[k, ]
  pts(g$x + c(-2, 2, -2, 2), c(41.5, 41.5, 37.5, 37.5), g$col, size = 1.9)
  txt(g$x - 5.5, 41.5, g$id, face = "bold", size = TAGS, hjust = 1)
  txt(g$x, 33.2, g$lab, size = PTS, col = MUTED)
}
gx <- setNames(G$x, G$id)
for (x0 in IX[2] + 1.2 + 1.8 * 0:3) seg(x0, 39.5, x0 + 1, 39.5, col = TEAL, lw = .45)
seg(IX[2] + 1.2 + 1.8 * 4, 39.5, CXB[1] - 1.2, 39.5, col = TEAL, lw = .45,
    arr = arrow(length = unit(1.4, "mm"), angle = 25, type = "closed"))
txt(mean(c(IX[2], CXB[1])), 37.4, "spillover", size = PTS - .5, col = TEAL, vjust = 1)
text_mm <- function(s, face) {
  grDevices::cairo_pdf(tempfile(fileext = ".pdf")); on.exit(grDevices::dev.off())
  grid::convertWidth(grid::grobWidth(grid::textGrob(s, gp = grid::gpar(fontfamily = FONT, fontsize = 7,
                                                                       fontface = face))), "mm", valueOnly = TRUE)
}
both <- arrow(length = unit(1.4, "mm"), angle = 25, ends = "both", type = "closed")
contrast <- function(x1, x2, y, name, what, col, from, above = TRUE, from2 = from) {
  stop_at <- if (above) y - .9 else y + .9
  seg(x1, from, x1, stop_at, col = "grey60", lw = .25, lty = "22")
  seg(x2, from2, x2, stop_at, col = "grey60", lw = .25, lty = "22")
  seg(x1 + .3, y, x2 - .3, y, col = col, lw = .5, arr = both)
  ly <- if (above) y + 2.2 else y - 2.4
  xm <- (x1 + x2) / 2
  wn <- text_mm(name, 2); ww <- text_mm(what, 1); gap <- 1.2
  x0 <- xm - (wn + gap + ww) / 2
  txt(x0, ly, name, col = col, face = "bold", hjust = 0)
  txt(x0 + wn + gap, ly, what, col = MUTED, hjust = 0)
}
contrast(gx[["1"]], gx[["5"]], 66, "Total", "1 vs 5", INK, YB1)
contrast(gx[["2"]], gx[["5"]], 59, "Indirect, could work from home", "2 vs 5", TEAL, YB1)
contrast(gx[["1"]], gx[["2"]], 52, "Direct", "1 vs 2", BROWN, YB1)
contrast(gx[["3"]], gx[["4"]], 14.5, "Indirect, cannot work from home", "3 vs 4", TEAL, YB0, above = FALSE)
add(annotate("path", x = gx[["1"]] + c(-3, -3, 24, 24), y = c(YB0, YB0 - 1.6, YB0 - 1.6, YB0),
             colour = "grey60", linewidth = .3, linejoin = "mitre"))
contrast(mean(gx[c("1", "2")]), gx[["5"]], 6.5, "Overall", "1 and 2 vs 5", INK, YB0 - 1.6, above = FALSE,
         from2 = YB0)
YC <- 34
add(annotate("segment", x = 0, xend = WID, y = -1.5, yend = -1.5, colour = "grey85", linewidth = .25))
txt(0, -3, "C", size = TAGS, hjust = 0, vjust = 1, face = "bold")
txt(6, -3.4, "Coverage: probability that an eligible worker in an\nintervention municipality is assigned to work from home",
    size = PTS, hjust = 0, vjust = 1, col = INK)
NP <- 8; DX <- 3.6; X0 <- 17
for (k in 1:3) {
  cov <- c(25, 50, 75)[k]; y <- -14.5 - (k - 1) * 6
  txt(X0 - 4, y, paste0(cov, "%"), hjust = 1, face = "bold")
  nh <- NP * cov / 100
  pts(X0 + (0:(NP - 1)) * DX, rep(y, NP), c(rep(BROWN, nh), rep(TEAL, NP - nh)), size = 1.9)
  txt(X0 + NP * DX + 1, y, paste0(nh, " of ", NP, " assigned"), hjust = 0, col = MUTED, size = PTS)
}
pts(X0, -32, BROWN, size = 1.9); txt(X0 + 2.2, -32, "assigned (group 1)", hjust = 0, size = PTS, col = MUTED)
pts(X0 + 27, -32, TEAL, size = 1.9); txt(X0 + 29.2, -32, "not assigned (group 2)", hjust = 0, size = PTS, col = MUTED)
txt(76, -3, "D", size = TAGS, hjust = 0, vjust = 1, face = "bold")
txt(82, -3.4, "Timing (autumn 2020)", size = PTS, hjust = 0, vjust = 1)
TX0 <- 84; TX1 <- 174; dx <- function(d) TX0 + d * (TX1 - TX0) / 108
YT <- -19
seg(dx(0), YT + 6.5, dx(108), YT + 6.5, col = MUTED, lw = .3)
for (d in c(0, 108)) seg(dx(d), YT + 6.5, dx(d), YT + 5.3, col = MUTED, lw = .3)
txt(dx(54), YT + 7.4, "Model fitted to positive tests, hospital admissions and deaths, 1 Sep to 18 Dec",
    size = PTS, col = MUTED, vjust = 0)
add(annotate("rect", xmin = dx(0), xmax = dx(48), ymin = YT - 1.3, ymax = YT + 1.3, fill = "grey85", colour = NA))
add(annotate("rect", xmin = dx(48), xmax = dx(98), ymin = YT - 1.3, ymax = YT + 1.3, fill = BROWN, colour = NA))
add(annotate("rect", xmin = dx(98), xmax = dx(108), ymin = YT - 1.3, ymax = YT + 1.3, fill = "grey85", colour = NA))
txt(dx(24), YT + 2.2, "No intervention", size = PTS, col = MUTED, vjust = 0)
txt(dx(73), YT + 2.2, "Trial: workplace contacts removed", size = PTS, col = BROWN, vjust = 0)
for (d in c(0, 48, 98)) seg(dx(d), YT - 1.3, dx(d), YT - 2.8, col = INK, lw = .3)
txt(dx(0) - 1, YT - 3.6, "1 Sep", size = PTS, vjust = 1, hjust = 0)
txt(dx(48), YT - 3.6, "19 Oct\nTime zero: municipalities\nrandomized, workers assigned", size = PTS, vjust = 1)
txt(dx(98), YT - 3.6, "8 Dec\nEnd of\nfollow-up", size = PTS, vjust = 1)
txt(dx(73), YT, "Follow-up, 51 days", size = PTS, col = "white", face = "bold")

p <- p + coord_fixed(xlim = c(0, WID), ylim = c(-YC, HGT), expand = FALSE, clip = "off") +
  theme(plot.margin = margin(0, 0, 0, 0))
save_figure(p, "fig1_design", WID, HGT + YC)
