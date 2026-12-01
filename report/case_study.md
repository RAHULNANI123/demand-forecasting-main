# Case Study: Store Item Demand Forecasting

*A business-audience summary. For technical detail and code, see the notebooks in `../notebooks/` and the main [README](../README.md).*

## The problem

A retailer with 10 stores and 50 items needs a 90-day-ahead forecast for every store-item
combination — 500 forecasts, refreshed regularly — to drive purchasing, staffing, and
cash-flow decisions. Forecast too low and shelves sit empty; forecast too high and capital
sits tied up in unsold inventory.

## What we built

Two forecasting approaches were built and compared on identical data and an identical
accuracy metric (SMAPE), so the choice between them could be made on evidence rather than
familiarity with one tool over another:

1. **Prophet**, fit independently for each of the 500 store-item series — the standard
   "one model per series" approach, valued for being interpretable out of the box.
2. **LightGBM**, a single model trained across all 500 series simultaneously, using store
   and item identity as features alongside recent-sales history and calendar effects.

## What we found

- **LightGBM was more accurate**, in every volume tier, on a stratified sample spanning
  low-, mid-, and high-selling items. See the README's results table for the full
  breakdown.
- **LightGBM is also cheaper to operate**: one training run covers all 500 series, versus
  fitting 500 separate Prophet models. At this scale that's minutes of difference — at a
  larger retailer with thousands of SKUs, it's the difference between a forecast that
  finishes overnight and one that doesn't.
- Forecast accuracy is naturally weaker for slow-selling items — a property of measuring
  error as a percentage on small numbers, not a sign the model handles them worse. This
  is worth flagging to anyone reading per-item forecasts so a low-volume item's forecast
  isn't misread as unreliable.

## Process notes (why this took real iteration, not just a single training run)

Two issues were caught before this model was considered done — both through the same
habit: never trust a forecast until it's been checked against something independent.

- **A trend-breaking bug.** An early version of the model treated the forecast year as a
  category rather than a number. Since the real forecast period is a year the model had
  never seen labeled during training, it produced a forecast *below* the prior year's
  total — despite five straight years of growth. Comparing the forecast's aggregate total
  against the historical growth trend, before trusting any individual chart, caught this
  immediately. That comparison is now a standing check, not a one-off.
- **A leakage bug in the comparison itself.** Some of the model's features summarized
  historical average sales per store/item/day — useful signal, but if those summaries are
  computed over the same period used to *score* the model, the score is inflated. This was
  fixed by recomputing those summaries using only data from before the evaluation window,
  for both models being compared, so the final comparison is apples-to-apples.

Neither issue changed the final recommendation, but both would have made the case for
LightGBM look artificially strong (or in the first case, catastrophically wrong) if they
had shipped unnoticed.

## Recommendation

Deploy the LightGBM model. It is deployed behind the dashboard in `../dashboard/app.py`.
