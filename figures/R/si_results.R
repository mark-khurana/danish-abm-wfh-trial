# SI Appendix: worked example, model checks, household contrast, occupation and age, municipal size.
source("figures/R/style.R")

# Why a real trial underestimates the indirect effect
example <- load_data("worked_example") %>%
  pivot_longer(-municipalities, names_to = "scenario", values_to = "risk") %>%
  mutate(x = c(control = 4, intervention = 1)[municipalities] + (scenario == "with_intervention"),
         scenario = factor(scenario, c("without_intervention", "with_intervention"),
                           c("Without the intervention", "With the intervention at 50% coverage")))
risk <- setNames(example$risk, example$x)
averted <- function(x) sprintf("%.1f averted", x)
gap <- function(before, after, x, label) list(
  annotate("segment", x = x, xend = x, y = before, yend = after, colour = TEAL, linewidth = .8,
           arrow = arrow(length = unit(1.6, "mm"), type = "closed")),
  annotate("text", x = x, y = 41, label = paste0(label, "\n", averted(before - after)), colour = TEAL,
           size = SMALL / .pt, fontface = "bold", lineheight = .95, vjust = 0))
worked <- ggplot(example, aes(x, risk)) +
  geom_col(aes(fill = scenario), width = .9) +
  geom_text(aes(y = 1.2, label = sprintf("%.1f", risk), colour = scenario), vjust = 0,
            size = SMALL / .pt, show.legend = FALSE) +
  gap(risk[["1"]], risk[["2"]], 1.5, "Indirect effect") +
  gap(risk[["4"]], risk[["5"]], 4.5, "Protection of controls") +
  annotate("path", x = c(2, 2, 5, 5), y = c(risk[["2"]] + .8, 36, 36, risk[["5"]] + .8), colour = "grey25", linewidth = .35) +
  annotate("label", x = 3.5, y = 36, label = paste("Trial estimate:", averted(risk[["5"]] - risk[["2"]])),
           size = SMALL / .pt, fontface = "bold", fill = "white", linewidth = 0) +
  scale_fill_manual(values = c("grey85", "grey45"), name = NULL) +
  scale_colour_manual(values = c("grey15", "white")) +
  scale_x_continuous(breaks = c(1.5, 4.5),
                     labels = c("Intervention municipalities\n(eligible workers not assigned)",
                                "Control municipalities\n(eligible workers)")) +
  scale_y_continuous(breaks = seq(0, 30, 10), expand = expansion(mult = c(0, .02))) +
  coord_cartesian(ylim = c(0, 48)) +
  labs(x = NULL, y = "Infections per 1,000") +
  theme_paper() + legend_below
save_figure(worked, "figS3_worked_example", 120, 85)

# Checks of the model without the intervention
a <- ggplot(load_data("attack_rate_age"), aes(age, 100 * median)) +
  geom_pointrange(aes(ymin = 100 * lower, ymax = 100 * upper), colour = TEAL, size = .2) +
  labs(x = "Age (years)", y = "Infected during follow-up (%)", tag = "A") + theme_paper()
b <- ggplot(load_data("household_attack_rate"), aes(household_size, 100 * median, colour = outcome)) +
  geom_pointrange(aes(ymin = 100 * lower, ymax = 100 * upper), size = .2, position = position_dodge(.4)) +
  scale_colour_manual(values = c(TEAL, BROWN), name = NULL) +
  labs(x = "Household size", y = "Household secondary attack rate (%)", tag = "B") + theme_paper() + legend_below
c <- ggplot(load_data("workers_in_household"), aes(workers_at_home, median)) +
  interval(colour = TEAL) + facet_wrap(~age, scales = "free_y") +
  labs(x = "Workers in the household", y = "Confirmed cases per 1,000 non-workers", tag = "C") + theme_paper()
save_figure((a + b) / c, "figS4_model_checks", 178, 150)

# Living with a worker assigned to work from home
household <- ggplot(load_data("household_contrast"), aes(coverage, averted, colour = age)) +
  geom_hline(yintercept = 0, colour = RULE) + interval(position = apart) + coverage_axis +
  scale_colour_manual(values = AGES, name = "Age (years)") +
  labs(x = "Coverage", y = "Infections averted per 1,000") + theme_paper() + legend_below
save_figure(household, "figS5_household", 120, 72)

# Indirect effect by municipal population
sizes <- c("smallest third" = MINT, "middle third" = TEAL, "largest third" = BROWN)
size <- load_data("municipality_size") %>%
  ggplot(aes(coverage, reduction_pct, colour = factor(population, names(sizes)))) +
  geom_hline(yintercept = 0, colour = RULE) + interval(position = apart) + coverage_axis +
  scale_colour_manual(values = sizes, name = "Municipal population") +
  labs(x = "Coverage", y = "Reduction in infections (%)") + theme_paper() + legend_below
save_figure(size, "figS7_municipality_size", 120, 72)

# Eligibility and protection by occupation and age
occupations <- c("Managers", "Professionals", "Associate professionals", "Clerical workers", "Service and sales",
                 "Agricultural workers", "Craft and trades", "Machine operators", "Elementary occupations")
measures <- c(eligible_pct = "Eligible to work\nfrom home (%)", averted_everyone = "Averted, everyone\n(per 1,000)",
              averted_not_eligible = "Averted, not eligible\n(per 1,000)")
by_group <- load_data("occupation_age") %>%
  mutate(label = ifelse(by == "occupation", occupations[suppressWarnings(as.integer(level))], level),
         label = factor(label, rev(c(occupations, names(AGES)))),
         measure = factor(measures[measure], measures),
         by = factor(by, c("occupation", "age"), c("Occupation", "Age"))) %>%
  ggplot(aes(mean, label)) +
  geom_linerange(aes(xmin = lower, xmax = upper), colour = TEAL, linewidth = .4, na.rm = TRUE) +
  geom_point(colour = TEAL, size = 1.4) +
  facet_grid(by ~ measure, scales = "free", space = "free_y", switch = "y") +
  labs(x = NULL, y = NULL) +
  theme_paper() + theme(strip.placement = "outside", panel.spacing.x = unit(10, "pt"))
save_figure(by_group, "figS6_occupation_age", 178, 95)
