# SI Appendix, Figs. S1 and S2: model fit, and municipal positive tests that were not fitted.
source("figures/R/style.R")

SSI <- "wfh_trial/data/ssi_ground_truth"
RENEWAL <- "wfh_trial/epidemia/output"
labels <- c(infections = "Infections per day", cases = "Positive tests per day",
            admissions = "New admissions per day", deaths = "Deaths per day")

ssi <- function(file, value, series) {
  read_delim(file.path(SSI, file), delim = ";", show_col_types = FALSE, col_types = cols(.default = "c")) %>%
    rename(date = 1) %>%
    filter(grepl("^\\d{4}-", date)) %>%
    transmute(date = as.Date(date), series, observed = as.numeric(gsub("\\.", "", trimws(.data[[value]]))))
}
observed <- bind_rows(
  ssi("Test_pos_over_time.csv", "NewPositive", "cases"),
  ssi("Newly_admitted_over_time.csv", "Total", "admissions"),
  ssi("Deaths_over_time.csv", "Antal_døde", "deaths"))
renewal <- bind_rows(
  read_csv(file.path(RENEWAL, "infections_daily.csv"), show_col_types = FALSE) %>% mutate(series = "infections"),
  read_csv(file.path(RENEWAL, "posterior_predictive.csv"), show_col_types = FALSE)) %>%
  transmute(date = as.Date(date), series, r_mean = mean, r_lower = lo, r_upper = hi)

daily <- load_data("calibration_daily") %>%
  left_join(observed, by = c("date", "series")) %>%
  left_join(renewal, by = c("date", "series")) %>%
  mutate(series = factor(labels[series], labels))

fit <- ggplot(daily, aes(date)) +
  geom_vline(xintercept = as.Date("2020-10-19"), colour = MUTED, linewidth = .3, linetype = "22") +
  geom_ribbon(aes(ymin = r_lower, ymax = r_upper, fill = "Renewal model"), alpha = .2) +
  geom_line(aes(y = r_mean, colour = "Renewal model"), linewidth = .6, linetype = "42") +
  geom_ribbon(aes(ymin = lower, ymax = upper, fill = "Agent-based model"), alpha = .3) +
  geom_line(aes(y = mean, colour = "Agent-based model"), linewidth = .5) +
  geom_point(aes(y = observed, shape = "Observed"), colour = "#4D4D4D", size = .8, stroke = 0, na.rm = TRUE) +
  facet_wrap(~series, scales = "free_y", strip.position = "left") +
  scale_colour_manual(values = c(TEAL, TAN), aesthetics = c("colour", "fill"), name = NULL) +
  scale_shape_manual(values = 16, name = NULL) +
  scale_x_date(date_breaks = "1 month", date_labels = "%b", expand = expansion(mult = .01)) +
  scale_y_continuous(labels = scales::comma, limits = c(0, NA), expand = expansion(mult = c(0, .05))) +
  labs(x = NULL, y = NULL) +
  theme_paper() + legend_below + theme(strip.placement = "outside", panel.spacing = unit(10, "pt"))
save_figure(fit, "figS1_calibration", 178, 120)

municipal <- load_data("calibration_municipality")
limits <- range(municipal$observed, municipal$lower, municipal$upper)
validation <- ggplot(municipal, aes(observed, simulated)) +
  geom_abline(colour = RULE, linewidth = .4) +
  geom_linerange(aes(ymin = lower, ymax = upper), colour = TEAL, alpha = .35, linewidth = .3) +
  geom_point(colour = TEAL, size = .9, stroke = 0) +
  coord_equal(xlim = limits, ylim = limits) +
  labs(x = "Observed positive tests per 1,000", y = "Simulated positive tests per 1,000") +
  theme_paper()
save_figure(validation, "figS2_municipalities", 90, 90)
