################################################################################
# COHERENT MULTI-POPULATION LEE-CARTER (Li & Lee–type)
#
# Provides `forecast_kappa2_coherent()` used by `Final.R` to produce coherent
# forecasts of regional kappa2 (Li & Lee style), plus `simulate_u_correlated()`
# for drawing bootstrap paths of the regional deviations u_{t,r} that are
# correlated across regions (rather than independent AR(1) noise per region),
# reflecting that regional mortality shocks (e.g. shared climate extremes)
# are typically spatially correlated.
################################################################################

#' Forecast kappa2 using the coherent Li & Lee decomposition.
#'
#' @param kappa2_matrix  Matrix (n_years x n_regions) of fitted kappa2 values.
#'                        Columns = regions, rows = years. Must have colnames.
#' @param n_ahead         Number of years to forecast.
#' @param weights         Optional vector of region weights (e.g. total
#'                        exposure). If NULL, uses equal weights (rowMeans).
#' @param verbose         Print diagnostics?
#' @return A list with:
#'   - kappa2_forecast: matrix (n_ahead x n_regions) of forecasted kappa2
#'   - kappa_fr:        numeric, common national factor (fitted)
#'   - kappa_fr_forecast: numeric, forecasted national factor
#'   - u_matrix:        matrix (n_years x n_regions) of fitted deviations
#'   - u_forecast:      matrix (n_ahead x n_regions) of forecasted deviations
#'   - phi:             named numeric vector of AR(1) coefficients per region
#'   - drift:           drift of the common national factor
#'   - arima_fr:        fitted ARIMA object for the common factor
#'   - ar_fits:         list of AR(1) fits per region
#'   - u_cov_matrix:    (n_regions x n_regions) covariance of AR(1) innovations
#'                       across regions, estimated from the regional residuals
#'   - u_cor_matrix:    corresponding cross-regional correlation matrix
#'   - u_chol:          upper-triangular Cholesky factor of u_cov_matrix, i.e.
#'                       t(u_chol) %*% u_chol == u_cov_matrix, for drawing
#'                       correlated innovations as z %*% u_chol with z ~ N(0, I)
forecast_kappa2_coherent <- function(
    kappa2_matrix,
    n_ahead,
    weights = NULL,
    verbose = TRUE
) {
    stopifnot(is.matrix(kappa2_matrix), ncol(kappa2_matrix) >= 2)
    R <- ncol(kappa2_matrix)
    region_names <- colnames(kappa2_matrix)
    if (is.null(region_names)) {
        region_names <- paste0("R", seq_len(R))
        colnames(kappa2_matrix) <- region_names
    }

    # === Step 1: Estimate common national κ^(F) ===
    if (!is.null(weights)) {
        stopifnot(length(weights) == R)
        w <- weights / sum(weights)
        kappa_fr <- as.numeric(kappa2_matrix %*% w)
    } else {
        kappa_fr <- rowMeans(kappa2_matrix)
    }

    if (verbose) {
        cat(
            "  Coherent LC: national kappa range =",
            sprintf("[%.3f, %.3f]", min(kappa_fr), max(kappa_fr)),
            "\n"
        )
    }

    # === Step 2: Fit Random Walk with Drift to κ^(F) ===
    arima_fr <- tryCatch(
        {
            forecast::auto.arima(
                kappa_fr,
                seasonal = FALSE,
                max.p = 2,
                max.q = 2
            )
        },
        error = function(e) {
            # Fallback to simple RW with drift
            tryCatch(
                stats::arima(kappa_fr, order = c(0, 1, 0), include.mean = TRUE),
                error = function(e2) NULL
            )
        }
    )

    if (!is.null(arima_fr)) {
        fc_fr <- forecast::forecast(arima_fr, h = n_ahead)
        kappa_fr_forecast <- as.numeric(fc_fr$mean)
        drift <- ifelse(
            "drift" %in% names(coef(arima_fr)),
            coef(arima_fr)["drift"],
            mean(diff(kappa_fr), na.rm = TRUE)
        )
    } else {
        # Ultimate fallback: linear drift
        drift <- mean(diff(kappa_fr), na.rm = TRUE)
        last_val <- tail(kappa_fr, 1)
        kappa_fr_forecast <- last_val + (1:n_ahead) * drift
        warning(
            "Coherent LC: ARIMA failed for national factor; using linear drift."
        )
    }

    if (verbose) {
        cat("  Coherent LC: national drift =", sprintf("%.5f", drift), "\n")
    }

    # === Step 3: Compute regional residuals u_{t,r} = κ_{t,r} - κ_t^(F) ===
    u_matrix <- sweep(kappa2_matrix, 1, kappa_fr, "-")

    # === Step 4: Fit AR(1) per region ===
    phi <- numeric(R)
    names(phi) <- region_names
    ar_fits <- vector("list", R)
    names(ar_fits) <- region_names

    for (r in seq_len(R)) {
        u_r <- u_matrix[, r]
        u_r_finite <- u_r[is.finite(u_r)]

        if (length(u_r_finite) < 4) {
            # Too short for AR(1): assume quick mean reversion
            phi[r] <- 0
            ar_fits[[r]] <- NULL
            next
        }

        ar_fit <- tryCatch(
            {
                stats::arima(u_r, order = c(1, 0, 0), include.mean = TRUE)
            },
            error = function(e) NULL
        )

        if (!is.null(ar_fit)) {
            phi[r] <- coef(ar_fit)["ar1"]
            ar_fits[[r]] <- ar_fit
        } else {
            phi[r] <- 0
            ar_fits[[r]] <- NULL
        }
    }

    # Clamp |phi| < 1 for stationarity
    phi <- pmin(pmax(phi, -0.99), 0.99)

    if (verbose) {
        cat(
            "  Coherent LC: AR(1) phi range =",
            sprintf("[%.3f, %.3f]", min(phi), max(phi)),
            "\n"
        )
    }

    # === Step 4b: Cross-regional correlation of AR(1) innovations ===
    # Regions can share common climate/health shocks, so the residuals of the
    # per-region AR(1) fits are pooled by year and their covariance is used
    # to draw *correlated* innovations in the bootstrap (Li & Lee style),
    # instead of treating u_{t,r} as independent across regions.
    residual_matrix <- matrix(NA_real_, nrow = nrow(u_matrix), ncol = R)
    colnames(residual_matrix) <- region_names
    for (r in seq_len(R)) {
        if (!is.null(ar_fits[[r]])) {
            res_r <- as.numeric(stats::residuals(ar_fits[[r]]))
            residual_matrix[seq_along(res_r), r] <- res_r
        } else {
            residual_matrix[, r] <- u_matrix[, r] -
                mean(u_matrix[, r], na.rm = TRUE)
        }
    }

    u_cov_matrix <- stats::cov(residual_matrix, use = "pairwise.complete.obs")
    # Fall back to a diagonal matrix if pairwise covariance couldn't be
    # estimated (e.g. too few overlapping observations).
    if (any(!is.finite(u_cov_matrix))) {
        fallback_var <- apply(residual_matrix, 2, stats::var, na.rm = TRUE)
        fallback_var[!is.finite(fallback_var) | fallback_var <= 0] <- 1e-4
        u_cov_matrix <- diag(fallback_var, nrow = R)
    }
    dimnames(u_cov_matrix) <- list(region_names, region_names)

    u_cov_matrix <- .nearest_pd_matrix(u_cov_matrix)
    u_cor_matrix <- stats::cov2cor(u_cov_matrix)
    u_chol <- chol(u_cov_matrix)

    if (verbose) {
        off_diag_cor <- u_cor_matrix[upper.tri(u_cor_matrix)]
        cat(
            "  Coherent LC: regional innovation correlation range =",
            sprintf("[%.3f, %.3f]", min(off_diag_cor), max(off_diag_cor)),
            "\n"
        )
    }

    # === Step 5: Forecast regional deviations ===
    u_forecast <- matrix(NA, nrow = n_ahead, ncol = R)
    colnames(u_forecast) <- region_names

    for (r in seq_len(R)) {
        if (!is.null(ar_fits[[r]])) {
            u_forecast[, r] <- as.numeric(
                predict(ar_fits[[r]], n.ahead = n_ahead)$pred
            )
        } else {
            # No AR fit: deviations revert to zero immediately.
            u_forecast[, r] <- rep(0, n_ahead)
        }
    }

    # === Step 6: Reconstruct regional κ forecast ===
    kappa2_forecast <- sweep(u_forecast, 1, kappa_fr_forecast, "+")
    colnames(kappa2_forecast) <- region_names

    if (!is.null(rownames(kappa2_matrix))) {
        last_year <- max(as.numeric(rownames(kappa2_matrix)))
        rownames(kappa2_forecast) <- as.character(
            (last_year + 1):(last_year + n_ahead)
        )
    }

    if (verbose) {
        cat(
            "  Coherent LC: forecast complete.",
            R,
            "regions x",
            n_ahead,
            "years ahead\n"
        )
    }

    list(
        kappa2_forecast = kappa2_forecast,
        kappa_fr = kappa_fr,
        kappa_fr_forecast = kappa_fr_forecast,
        u_matrix = u_matrix,
        u_forecast = u_forecast,
        phi = phi,
        drift = drift,
        arima_fr = arima_fr,
        ar_fits = ar_fits,
        u_cov_matrix = u_cov_matrix,
        u_cor_matrix = u_cor_matrix,
        u_chol = u_chol
    )
}

#' Project a symmetric matrix onto the nearest positive-definite matrix.
#'
#' Empirical covariance matrices estimated from short/pairwise-incomplete
#' residual series can be non-positive-definite. This clips negative
#' eigenvalues to a small positive floor so `chol()` succeeds downstream.
#'
#' @param mat     Symmetric numeric matrix.
#' @param epsilon Minimum eigenvalue floor.
#' @return A positive-definite matrix of the same dimension.
.nearest_pd_matrix <- function(mat, epsilon = 1e-8) {
    mat <- (mat + t(mat)) / 2
    eig <- eigen(mat, symmetric = TRUE)
    vals <- pmax(eig$values, epsilon)
    mat_pd <- eig$vectors %*% diag(vals, nrow = length(vals)) %*% t(eig$vectors)
    mat_pd <- (mat_pd + t(mat_pd)) / 2
    dimnames(mat_pd) <- dimnames(mat)
    mat_pd
}

#' Simulate correlated regional AR(1) deviation paths (Li & Lee style).
#'
#' Draws bootstrap paths of the regional deviations u_{t,r} that share a
#' single AR(1) coefficient per region but whose innovations are correlated
#' across regions (using the Cholesky factor of the fitted cross-regional
#' innovation covariance), rather than independent per-region white noise.
#'
#' @param u_last  Numeric vector (n_regions) of last fitted deviations.
#' @param phi     Named numeric vector (n_regions) of AR(1) coefficients,
#'                as returned by `forecast_kappa2_coherent()$phi`.
#' @param u_chol  Upper-triangular Cholesky factor of the innovation
#'                covariance matrix, as returned by
#'                `forecast_kappa2_coherent()$u_chol`.
#' @param n_ahead Number of years to simulate ahead.
#' @param n_sims  Number of bootstrap paths to draw.
#' @return Array (n_sims x n_ahead x n_regions) of simulated deviations.
simulate_u_correlated <- function(u_last, phi, u_chol, n_ahead, n_sims) {
    R <- length(u_last)
    stopifnot(length(phi) == R, nrow(u_chol) == R, ncol(u_chol) == R)

    u_arr <- array(NA_real_, dim = c(n_sims, n_ahead, R))
    for (b in seq_len(n_sims)) {
        prev_u <- u_last
        for (s in seq_len(n_ahead)) {
            eps <- as.numeric(matrix(stats::rnorm(R), nrow = 1) %*% u_chol)
            cur_u <- phi * prev_u + eps
            u_arr[b, s, ] <- cur_u
            prev_u <- cur_u
        }
    }
    u_arr
}
