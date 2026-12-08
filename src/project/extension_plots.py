"""Plot the two networks on matched original and delayed execution scenarios."""


def cost_figure(scenarios, destination):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        1, 3, figsize=(12, 4), sharey=True, constrained_layout=True
    )
    for axis, (name, frame) in zip(axes, scenarios.groupby("scenario", sort=False)):
        for strategy, label, color in [
            ("lstm", "Ordinary LSTM", "#33485d"),
            ("lstm_cpd_validated", "Selected CPD", "#087b70"),
            ("long_only", "Long only", "#b25232"),
        ]:
            data = frame.loc[frame.strategy.eq(strategy)]
            axis.plot(
                data.cost_bps, data.sharpe_ratio, marker="o", label=label, color=color
            )
        axis.axhline(0, color="grey", lw=0.8)
        axis.set(title=name, xlabel="One-way cost (bps)")
    axes[0].set_ylabel("Annualized Sharpe")
    axes[-1].legend(fontsize=8)
    fig.savefig(destination, dpi=160)
    plt.close(fig)
