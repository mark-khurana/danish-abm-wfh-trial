# Fig. 2: direct and indirect effects of working from home, and protection by income.
source("figures/R/style.R")

effects <- load_data("effects") %>% filter(estimand == "effect")
income <- load_data("income")

panel_names <- c(direct = "Direct\nassigned vs not", indirect = "Indirect\neligible, not assigned",
                 total = "Total\nassigned", overall = "Overall\nall eligible")
quartiles <- c(Q1 = "Q1\n(lowest)", Q2 = "Q2", Q3 = "Q3", Q4 = "Q4\n(highest)", missing = "No income\nrecord")
income <- income %>% mutate(income = factor(quartiles[income], quartiles))

a <- effects %>%
  filter(group == "eligible workers") %>%
  mutate(effect = factor(panel_names[effect], panel_names)) %>%
  ggplot(aes(coverage, averted)) +
  geom_line(colour = TEAL, linewidth = .4) +
  interval(colour = TEAL) +
  facet_wrap(~effect, nrow = 1) +
  coverage_axis +
  scale_y_continuous(limits = c(0, 15)) +
  labs(x = "Coverage", y = "Infections averted per 1,000", tag = "A") +
  theme_paper() + theme(panel.spacing.x = unit(8, "pt"))

b <- effects %>%
  filter(grepl("^not eligible", group)) %>%
  mutate(age = sub("not eligible ", "", group), title = "Indirect\nnot eligible, by age") %>%
  ggplot(aes(coverage, averted, colour = age)) +
  geom_line(position = apart, linewidth = .4) +
  interval(position = apart) +
  facet_wrap(~title) +
  coverage_axis +
  scale_y_continuous(limits = c(0, 5.25)) +
  scale_colour_manual(values = AGES, name = NULL) +
  labs(x = "Coverage", y = NULL, tag = "B") +
  theme_paper() + legend_top_left

c <- income %>%
  filter(measure == "eligible_pct") %>%
  ggplot(aes(income, mean)) +
  geom_col(fill = TEAL, width = .6) +
  geom_text(aes(label = sprintf("%.1f", mean)), vjust = -.5, size = SMALL / .pt, colour = INK) +
  scale_y_continuous(limits = c(0, 27), expand = c(0, 0)) +
  labs(x = "Household income", y = "Eligible residents (%)", tag = "C") +
  theme_paper()

groups <- c(averted_assigned_per1000 = "Assigned to work from home", averted_not_assigned_per1000 = "Not assigned")
d <- income %>%
  filter(measure %in% names(groups)) %>%
  mutate(group = factor(groups[measure], groups)) %>%
  ggplot(aes(income, mean, colour = group)) +
  interval(position = position_dodge(width = .5)) +
  scale_colour_manual(values = c(BROWN, TEAL), name = NULL) +
  scale_y_continuous(limits = c(0, NA)) +
  labs(x = "Household income", y = "Infections averted\nper 1,000 residents", tag = "D") +
  theme_paper() + legend_top_left

figure <- wrap_elements(a + b + plot_layout(widths = c(4, 1.3))) /
  wrap_elements(c + d + plot_layout(widths = c(1, 1.4)))
save_figure(figure, "fig2_effects_income", 178, 108)
