# Fig. 3: protection of control municipalities, and what a real trial would estimate.
source("figures/R/style.R")

a <- load_data("spillover") %>%
  filter(community_contact == "commuting") %>%
  mutate(municipalities = factor(municipalities, c("intervention", "control"),
                                 c("Intervention municipalities", "Control municipalities"))) %>%
  ggplot(aes(coverage, averted, colour = municipalities)) +
  geom_line(position = apart, linewidth = .4) +
  interval(position = apart) +
  coverage_axis +
  scale_y_continuous(limits = c(0, 5.3)) +
  scale_colour_manual(values = c(TEAL, GREY), name = NULL) +
  guides(colour = guide_legend(ncol = 1)) +
  labs(x = "Coverage", y = "Infections averted\nper 1,000 residents", tag = "A") +
  theme_paper() + theme(legend.position = "top", legend.justification = "left")

rows <- c("overall, eligible" = "Overall effect: all who\ncould work from home",
          "total, eligible" = "Total effect: assigned\nto work from home",
          "indirect, not eligible" = "Indirect effect: cannot\nwork from home",
          "indirect, eligible" = "Indirect effect: could work\nfrom home, not assigned")
set.seed(1)
trials <- load_data("trials") %>%
  mutate(estimand = factor(estimand, c("effect", "trial estimate"), c("Our emulation: same residents with vs without intervention",
                             "Two-stage trial: intervention vs control municipalities")),
         row = match(comparison, names(rows)) + ifelse(grepl("^Two-stage", estimand), -.2, .2))
means <- trials %>%
  group_by(row) %>%
  summarise(se = sd(averted) / sqrt(n()), averted = mean(averted))

b <- ggplot(trials, aes(averted, row)) +
  geom_vline(xintercept = 0, colour = RULE, linewidth = .4) +
  geom_point(aes(colour = estimand), position = position_jitter(width = 0, height = .09),
             size = .8, alpha = .55, stroke = 0) +
  geom_errorbar(data = means, aes(xmin = averted - 1.96 * se, xmax = averted + 1.96 * se),
                orientation = "y", width = .2, linewidth = .45, colour = INK) +
  geom_segment(data = means, aes(xend = averted, y = row - .17, yend = row + .17), linewidth = .7, colour = INK) +
  scale_colour_manual(values = c(TEAL, GREY), name = NULL) +
  guides(colour = guide_legend(ncol = 1, override.aes = list(size = 2, alpha = 1))) +
  scale_y_continuous(breaks = seq_along(rows), labels = unname(rows), expand = expansion(add = .5)) +
  labs(x = "Infections averted per 1,000, at 50% coverage", y = NULL, tag = "B") +
  theme_paper() + theme(legend.position = "top", legend.justification = "left")

save_figure(a + b + plot_layout(widths = c(.68, 1.32)), "fig3_spillover", 178, 74)
