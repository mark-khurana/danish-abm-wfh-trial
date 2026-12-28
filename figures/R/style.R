# Shared look of every figure: one palette, one theme, sizes in millimetres.
suppressPackageStartupMessages({
  library(ggplot2); library(dplyr); library(tidyr); library(readr); library(patchwork)
})

TEAL <- "#01665E"; BROWN <- "#8C510A"; MINT <- "#35978F"; TAN <- "#BF812D"
INK <- "#1a1a1a"; MUTED <- "#6b6b6b"; RULE <- "#d9d9d9"; GREY <- "grey45"
AGES <- c("0-19" = MINT, "20-69" = TEAL, "70+" = BROWN)
FONT <- "Helvetica"
SMALL <- 7
MM <- 1 / 25.4

update_geom_defaults("text", list(family = FONT))
update_geom_defaults("label", list(family = FONT))

theme_paper <- function() {
  theme_minimal(base_size = 9, base_family = FONT) +
    theme(
      legend.position = "none",
      legend.title = element_text(size = SMALL),
      legend.text = element_text(size = SMALL),
      legend.key.height = unit(6, "pt"),
      panel.grid = element_blank(),
      panel.border = element_rect(colour = RULE, fill = NA, linewidth = .4),
      axis.ticks = element_line(colour = RULE, linewidth = .3),
      axis.ticks.length = unit(1.2, "pt"),
      axis.text = element_text(size = SMALL, colour = INK),
      axis.title = element_text(size = SMALL, colour = INK),
      strip.text = element_text(size = SMALL, colour = INK),
      plot.tag = element_text(size = 9, face = "bold"),
      plot.margin = margin(4, 8, 3, 4)
    )
}

legend_top_left <- theme(
  legend.position = "inside", legend.position.inside = c(.02, .98),
  legend.justification = c(0, 1), legend.background = element_blank())
legend_below <- theme(legend.position = "bottom")

coverage_axis <- scale_x_continuous(
  breaks = c(25, 50, 75), labels = function(x) paste0(x, "%"), expand = expansion(mult = .15))
apart <- position_dodge(width = 6)
interval <- function(...) geom_pointrange(aes(ymin = lower, ymax = upper), size = .2, ...)

args <- commandArgs(trailingOnly = TRUE)
DATA <- if (length(args) >= 1) args[1] else "figures/data"
OUT <- if (length(args) >= 2) args[2] else "figures/output"
dir.create(OUT, showWarnings = FALSE, recursive = TRUE)

load_data <- function(name) read_csv(file.path(DATA, paste0(name, ".csv")), show_col_types = FALSE)

save_figure <- function(plot, name, width, height) {
  for (type in c("pdf", "png")) {
    ggsave(file.path(OUT, paste0(name, ".", type)), plot, width = width * MM, height = height * MM,
           units = "in", dpi = 300, bg = "white", device = if (type == "pdf") cairo_pdf else "png")
  }
  message("  ", name)
}
