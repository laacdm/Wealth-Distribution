# Shiny supplies the page, reactive server, and output renderers. NumPy and
# Matplotlib are used only to prepare the model results for display.
from shiny import App, ui, render, reactive
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# These are the interface between this app and the economic model:
# Params configures the model, solve_equilibrium runs it, and summarize
# computes the lifecycle and wealth statistics shown below.
from huggett1996 import (
    Params,
    cumulative_wealth_distribution,
    solve_equilibrium,
    summarize,
)


# The page contains a parameter sidebar and tabs for equilibrium summaries,
# lifecycle profiles, inequality, the wealth distribution, and policy results.
app_ui = ui.page_fluid(
    ui.h2("Huggett (1996) Wealth Distribution Model"),
    ui.p(
        "This Shiny app solves the Huggett (1996) life-cycle economy with idiosyncratic income shocks "
        "using the exact Huggett (1993) transition-matrix method and displays the resulting equilibrium allocation, "
        "lifecycle wealth profile, and stationary distribution."
    ),
    ui.br(),
    ui.layout_sidebar(
        ui.sidebar(
            # Preferences used by solve_household() in huggett1996.py.
            ui.input_slider(
                "beta",
                "Discount factor (β):",
                min=0.90,
                max=0.99,
                value=1.011 / 1.011,
                step=0.001,
            ),
            ui.input_slider(
                "sigma",
                "Risk aversion (σ):",
                min=1.0,
                max=3.0,
                value=1.5,
                step=0.1,
            ),
            # Demographic growth used when stationary_distribution() builds
            # age-specific population mass.
            ui.input_slider(
                "n_pop",
                "Population growth rate (n):",
                min=0.0,
                max=0.03,
                value=0.012,
                step=0.001,
            ),
            # Asset-grid bounds and spacing passed into make_asset_grid().
            ui.input_slider(
                "grid_spacing",
                "Asset grid spacing:",
                min=0.20,
                max=0.50,
                value=0.30,
                step=0.01,
            ),
            ui.input_slider(
                "a_max",
                "Upper asset grid bound:",
                min=10.0,
                max=40.0,
                value=25.0,
                step=1.0,
            ),
            # Selects the requested borrowing constraint from Params.
            ui.input_select(
                "a_min_type",
                "Borrowing constraint:",
                choices=["zero", "neg_wage"],
                selected="zero",
            ),
            ui.hr(),
            # This event triggers the model and comparison solves below.
            ui.input_action_button("run_model", "Compute Model", class_="btn-primary btn-lg"),
            ui.output_text("status"),
        ),
        # Each panel is connected to a render function in server().
        ui.navset_tab(
            ui.nav_panel(
                "Summary",
                ui.output_text_verbatim("summary_stats"),
            ),
            ui.nav_panel(
                "Lifecycle Wealth Profile (Uncertain Lifecycles)",
                ui.output_plot("plot_lifecycle"),
            ),
            ui.nav_panel(
                "Certain-Lifetime Wealth Gini",
                ui.output_plot("plot_gini_certain"),
            ),
            ui.nav_panel(
                "Uncertain-Lifetime Wealth Gini",
                ui.output_plot("plot_gini_uncertain"),
            ),
            ui.nav_panel(
                "Cumulative Stationary Wealth Distribution",
                ui.output_plot("plot_distribution"),
            ),
            ui.nav_panel(
                "Asset Policy",
                ui.output_plot("plot_policy"),
            ),
        ),
    ),
)


def server(input, output, session):
    # Keep completed model results separate from the current computation state
    # so all output renderers can react to the same solve.
    model_results = reactive.Value(None)
    computation_status = reactive.Value("idle")

    def compute_model():
        # Convert UI input values into the Params object consumed by
        # solve_equilibrium() in huggett1996.py.
        params = Params(
            beta=input.beta(),
            sigma=input.sigma(),
            n_pop=input.n_pop(),
            grid_spacing=input.grid_spacing(),
            a_max=input.a_max(),
            a_min_type=input.a_min_type(),
            verbose=False,
        )
        # The primary solve supplies the summary, lifecycle, distribution,
        # and policy panels. summarize() calls lifecycle_statistics().
        res = solve_equilibrium(params)
        stats = summarize(params, res)

        # Gini panels compare the same model under both lifetime assumptions
        # and both borrowing limits; each solve uses the model's full
        # household, distribution, and equilibrium routines.
        comparison = {}
        for lifetime_type, certain_lifetimes in (("certain", True), ("uncertain", False)):
            comparison[lifetime_type] = {}
            for a_min_type in ("zero", "neg_wage"):
                comparison_params = Params(
                    beta=params.beta,
                    sigma=params.sigma,
                    n_pop=params.n_pop,
                    grid_spacing=params.grid_spacing,
                    a_max=params.a_max,
                    a_min_type=a_min_type,
                    verbose=False,
                )
                comparison_res = solve_equilibrium(
                    comparison_params, certain_lifetimes=certain_lifetimes
                )
                comparison[lifetime_type][a_min_type] = summarize(
                    comparison_params, comparison_res
                )
        return {
            "params": params,
            "res": res,
            "stats": stats,
            "comparison": comparison,
        }

    @reactive.effect
    @reactive.event(input.run_model)
    def _():
        # Run only when the button is clicked, then publish results to all
        # output renderers once the calculations finish.
        computation_status.set("computing")
        with ui.Progress(min=1, max=100) as p:
            p.set(message="Computing equilibrium...", detail="Solving the model and its stationary distribution")
            try:
                results = compute_model()
                model_results.set(results)
                computation_status.set("done")
            except Exception as exc:
                print(f"Error: {exc}")
                computation_status.set("idle")

    @output
    @render.text
    def status():
        # Report whether the equilibrium calculation has started or finished.
        state = computation_status.get()
        if state == "computing":
            return "Computing model... Please wait."
        results = model_results.get()
        if results is None:
            return "Ready to compute model."
        return "Model computed successfully."

    @output
    @render.text
    def summary_stats():
        # Display selected Params, equilibrium prices/transfers from
        # solve_equilibrium(), and aggregate statistics from summarize().
        state = computation_status.get()
        if state == "computing":
            return "⏳ Computing model..."

        results = model_results.get()
        if results is None:
            return "No model results yet. Click 'Compute Model' to run the model."

        params = results["params"]
        res = results["res"]
        stats = results["stats"]

        summary = f"""=== Parameters ===
Beta: {params.beta:.3f}
Sigma: {params.sigma:.2f}
Population growth n: {params.n_pop:.3f}
Asset grid spacing: {params.grid_spacing:.2f}
Asset grid max: {params.a_max:.1f}
Borrowing constraint: {params.a_min_type}

=== Equilibrium Results ===
Interest rate r: {res['r'] * 100:.3f}%
Wage rate w: {res['w']:.4f}
Income tax rate tau: {res['tau'] * 100:.3f}%
Social security benefit b: {res['b']:.4f}
Bequest transfer Tr: {res['Tr']:.4f}
Mean assets: {stats['mean_a']:.4f}
Wealth Gini: {stats['gini']:.4f}
"""
        return summary

    @output
    @render.plot
    def plot_lifecycle():
        # Plot age-specific means and quantiles returned by
        # lifecycle_statistics(mu, a_grid) in huggett1996.py.
        results = model_results.get()
        if results is None:
            return

        stats = results["stats"]
        age = 19 + np.arange(1, len(stats["age_assets"]) + 1)

        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(age, stats["age_assets"], color="tab:blue", linewidth=2, label="Mean")
        quantile_labels = ((0, "10th quantile"), (1, "25th quantile"), (2, "50th quantile"))
        quantile_styles = ("--", "-.", ":")
        for (quantile_index, label), style in zip(quantile_labels, quantile_styles):
            ax.plot(
                age,
                stats["age_quantiles"][:, quantile_index],
                linestyle=style,
                linewidth=1.8,
                label=label,
            )
        ax.set_xlabel("Age")
        ax.set_ylabel("Assets / wealth")
        ax.set_title("Life-cycle wealth profile (earnings and lifetime uncertainty)")
        ax.set_xlim(20, 90)
        ax.set_ylim(-2, 14)
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        return fig

    def gini_plot(results, lifetime_type):
        # Choose the precomputed comparison for this lifetime assumption and
        # plot age-specific Ginis calculated from the model's distribution.
        comparison = results["comparison"][lifetime_type]
        ages = np.array([30, 40, 50, 60, 70, 75])
        age_indices = ages - 20
        a_min_type = input.a_min_type()
        borrowing_label = (
            "Borrowing limit = 0"
            if a_min_type == "zero"
            else "Borrowing limit = -w"
        )

        fig, ax = plt.subplots(figsize=(8, 4.5))
        # These age-specific Ginis summarize the cross-sectional asset
        # distributions generated by the model's lifecycle transition law.
        age_gini = comparison[a_min_type]["age_gini"]
        ax.plot(
            ages,
            age_gini[age_indices],
            marker="o",
            linewidth=2,
            label=borrowing_label,
            color="tab:blue",
        )
        ax.set_xlabel("Age")
        ax.set_ylabel("Wealth Gini coefficient")
        ax.set_title(
            f"Wealth inequality: {lifetime_type} lifecycles "
            f"(risk aversion = {results['params'].sigma:.1f}, {borrowing_label})"
        )
        ax.set_xticks(ages)
        ax.set_xlim(30, 75)
        ax.set_ylim(0, 1)
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        return fig

    @output
    @render.plot
    def plot_gini_certain():
        # Reuse the common Gini plotter with survival disabled until terminal age.
        results = model_results.get()
        if results is None:
            return
        return gini_plot(results, "certain")

    @output
    @render.plot
    def plot_gini_uncertain():
        # Use the mortality profile configured by survival_probabilities().
        results = model_results.get()
        if results is None:
            return
        return gini_plot(results, "uncertain")

    @output
    @render.plot
    def plot_distribution():
        # Collapse mu over age and earnings states, then display the cumulative
        # population mass at each asset threshold.
        results = model_results.get()
        if results is None:
            return

        res = results["res"]
        mu = res["mu"]
        a_grid = res["a_grid"]
        _, cumulative_mass = cumulative_wealth_distribution(mu, a_grid)

        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(a_grid, cumulative_mass, color="tab:orange", linewidth=2)
        ax.set_ylim(0, 1)
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.set_yticklabels([f"{tick:.0%}" for tick in np.linspace(0, 1, 6)])
        ax.set_xlabel("Assets")
        ax.set_ylabel("Cumulative population share")
        ax.set_title("Cumulative stationary wealth distribution")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        return fig

    @output
    @render.plot
    def plot_policy():
        # Read the EGM asset policy returned by solve_household() and plot the
        # young-age policy averaged across earnings states.
        results = model_results.get()
        if results is None:
            return

        res = results["res"]
        a_grid = res["a_grid"]
        a_pol = res["a_pol"]

        policy_series = a_pol[0, :, :].mean(axis=1)

        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(a_grid, policy_series, label="Average policy", linewidth=2)
        ax.plot(a_grid, a_grid, "k--", linewidth=1, alpha=0.5, label="45° line")
        ax.set_xlabel("Current assets")
        ax.set_ylabel("Next-period assets")
        ax.set_title("Policy function")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        return fig


# Connect the page definition to its reactive server callbacks.
app = App(app_ui, server)


if __name__ == "__main__":
    # Allow this file to launch the web app directly.
    app.run()
