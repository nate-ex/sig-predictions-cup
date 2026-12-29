"""Election-night system (v0 foundation).

Pipeline: results sources (DDHQ / state Clarity / replay) -> ``results.ResultsHub``
-> ``model.RaceModel`` (late-count projection, runoff, RCV) with a national factor from
``national`` -> race win probabilities. Nothing in this package places orders; the
projections are inputs for the fair-value layer and the (future) election-night bots,
which still go through the risk manager.
"""
