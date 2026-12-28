# Renewal model of the Danish epidemic: daily infections and case detection, autumn 2020.
#
#   Rscript wfh_trial/epidemia/fit_renewal_model.R nuts wfh_trial/epidemia/output
#
# Input: dk_daily.csv (tests, positive tests, admissions and deaths; Statens Serum Institut).
# Priors and delay distributions, with their sources, are in the SI Appendix.
suppressPackageStartupMessages({library(epidemia); library(dplyr); library(rstanarm)})
args <- commandArgs(trailingOnly = TRUE)
MODE <- if (length(args) >= 1) args[1] else "vb"
OUT  <- if (length(args) >= 2) args[2] else "wfh_trial/epidemia/output"
ONSET_TO_TEST <- as.numeric(Sys.getenv("ONSET_TO_TEST", "2"))
B_SD <- as.numeric(Sys.getenv("TEST_ELASTICITY_SD", "0.15"))
RW_SCALE <- as.numeric(Sys.getenv("RW_SCALE", "0.2"))
dir.create(OUT, showWarnings = FALSE, recursive = TRUE)
options(mc.cores = as.integer(Sys.getenv("MC_CORES", parallel::detectCores())))
set.seed(20201019)

POP <- 5837213
WINDOW_START <- as.Date("2020-09-01")
here <- "wfh_trial/epidemia"
d <- read.csv(file.path(here, "dk_daily.csv"))
d$date <- as.Date(d$date)
d$pop <- POP
d$ltests <- log(d$tests) - 11.1968
d$weekday <- factor(weekdays(d$date), levels = c("Monday","Tuesday","Wednesday","Thursday",
                                                  "Friday","Saturday","Sunday"))
pre <- d$date < WINDOW_START
for (v in c("cases", "admissions", "deaths")) d[[v]][pre] <- NA
SEED_DAYS <- 10L
d$week <- as.integer(floor(as.numeric(d$date - min(d$date)) / 7)) + 1L
d$week[seq_len(SEED_DAYS)] <- NA

N <- 2e6
inc  <- rlnorm(N, 1.621, 0.418)
cv <- 0.45; m <- 17.8; o2d <- rgamma(N, shape = 1 / cv^2, scale = m * cv^2)
o2h <- rweibull(N * 2, shape = 0.845, scale = 5.506); o2h <- o2h[o2h <= 31][seq_len(N)]
disc <- function(x, n = 100) { p <- tabulate(pmax(1, ceiling(x)), nbins = n) / length(x); p / sum(p) }
gt_shape <- (5.20 / 1.72)^2; gt_scale <- 1.72^2 / 5.20
gen <- disc(rgamma(N, shape = gt_shape, scale = gt_scale), 30)
i2death <- disc(inc + o2d, 100)
i2adm   <- disc(inc + o2h, 60)
i2case  <- disc(inc + ONSET_TO_TEST, 40)

rt <- epirt(formula = as.formula(sprintf("R(country, date) ~ 1 + rw(time = week, prior_scale = %g, noncentred = TRUE)", RW_SCALE)),
            link = scaled_logit(6), prior_intercept = normal(log(1.2 / (6 - 1.2)), 0.5))
inf <- epiinf(gen = gen, seed_days = SEED_DAYS,
              prior_seeds = rstanarm::exponential(1 / 150),
              pop_adjust = TRUE, pops = pop, prior_susc = normal(0.985, 0.003))
logit <- function(p) log(p / (1 - p))
cases <- epiobs(cases ~ 1 + ltests + weekday, i2o = i2case, link = "logit",
                family = "neg_binom",
                prior_intercept = normal(logit(0.64), 0.111),
                prior = normal(c(0.7, rep(0, 6)), c(B_SD, rep(0.5, 6))),
                prior_aux = rstanarm::normal(0, 1), prior_aux_on = "inv_sqrt")
deaths <- epiobs(deaths ~ 1, i2o = i2death, link = "logit", family = "neg_binom",
                 prior_intercept = normal(logit(0.0068), 1.5),
                 prior_aux = rstanarm::normal(0, 1), prior_aux_on = "inv_sqrt")
adm <- epiobs(admissions ~ 1, i2o = i2adm, link = "logit", family = "neg_binom",
              prior_intercept = normal(logit(0.029), 1.5),
              prior_aux = rstanarm::normal(0, 1), prior_aux_on = "inv_sqrt")

args_fit <- list(rt = rt, inf = inf, obs = list(cases, deaths, adm), data = d, seed = 12345)
if (MODE == "vb") {
  args_fit$algorithm <- "fullrank"; args_fit$iter <- 5e4; args_fit$tol_rel_obj <- 1e-3
} else {
  args_fit$algorithm <- "sampling"; args_fit$chains <- 4; args_fit$iter <- 2000
  args_fit$control <- list(adapt_delta = 0.95, max_treedepth = 15)
  args_fit$iter <- 3000
}
fm <- do.call(epim, args_fit)
saveRDS(fm, file.path(OUT, sprintf("fit_%s.rds", MODE)))

q <- function(x) c(mean = mean(x), lo = unname(quantile(x, .025)), hi = unname(quantile(x, .975)))
pi_ <- epidemia::posterior_infections(fm)
inf_draws <- pi_$draws
dates <- pi_$time
infd <- data.frame(date = dates, t(apply(inf_draws, 2, q)))
write.csv(infd, file.path(OUT, "infections_daily.csv"), row.names = FALSE)
asc <- epidemia::posterior_linpred(fm, type = "cases", transform = TRUE)
ascd <- data.frame(date = asc$time, t(apply(asc$draws, 2, q)))
write.csv(ascd, file.path(OUT, "ascertainment_daily.csv"), row.names = FALSE)
rtd <- epidemia::posterior_rt(fm); write.csv(data.frame(date = rtd$time, t(apply(rtd$draws, 2, q))),
                                   file.path(OUT, "rt_daily.csv"), row.names = FALSE)
cum <- t(apply(inf_draws, 1, cumsum)) / POP
sero <- function(day) {
  i <- which(dates == as.Date(day) - 14); q(0.015 + cum[, i])
}
val <- rbind(`19 Sep (obs 2.0%, 1.7-2.4)` = sero("2020-09-19"),
             `6 Nov (obs 2.4%, 1.9-2.8)`  = sero("2020-11-06"))
mat <- as.matrix(fm)
ifr <- plogis(mat[, grep("^deaths\\|\\(Intercept\\)", colnames(mat))])
ihr <- plogis(mat[, grep("^admissions\\|\\(Intercept\\)", colnames(mat))])
b   <- mat[, grep("^cases\\|ltests", colnames(mat))]
w <- dates >= WINDOW_START
summ <- rbind(`infections 1 Sep - 8 Dec` = q(rowSums(inf_draws[, w])),
              `IFR (estimated)` = q(ifr), `IHR (estimated)` = q(ihr),
              `test elasticity b` = q(b))
sink(file.path(OUT, "summary.txt"))
cat("epidemia fit,", MODE, "| onset->test", ONSET_TO_TEST, "d | b sd", B_SD, "| rw", RW_SCALE, "\n\n")
print(round(summ, 5)); cat("\nValidation against Espenhain 2021 (baseline 1.5% on 4 May added):\n")
print(round(val * 100, 2))
if (MODE != "vb") {
  cat("\n"); rstan::check_hmc_diagnostics(fm$stanfit)
  sm <- rstan::summary(fm$stanfit)$summary
  cat(sprintf("\nmax Rhat %.3f; min n_eff %.0f; divergences %d; treedepth hits %d of %d\n",
              max(sm[, "Rhat"], na.rm = TRUE), min(sm[, "n_eff"], na.rm = TRUE),
              rstan::get_num_divergent(fm$stanfit), rstan::get_num_max_treedepth(fm$stanfit),
              length(rstan::get_divergent_iterations(fm$stanfit))))
}
sink()
cat(readLines(file.path(OUT, "summary.txt")), sep = "\n")
