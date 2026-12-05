# Decisions

The supplied dataset contains multiple symbols. The normalization selects NVDA without modifying the source or adjusting prices again. The manifest records both the source and normalized data hashes. DVC revision and MLflow run are null in this checkpoint because those systems have yet to be integrated.

The last row has no label. Negative moves and ties map to DOWN. Features are ratios or changes computed from information available through the current session. The causal baseline uses up to 60 already revealed transitions.

The first 60% of rows supplies fitting data for the model selection comparison. The next 15% is used to select between regularized logistic regression and the baseline by Brier loss. The last 25% is held out for reporting. At each fitting boundary the latest training label becomes known at that boundary's close. The baseline rolls forward using only labels known as of each scored close.

The baseline won the selection period (0.24461 versus 0.25117 Brier), so it remains selected. Logistic regression scored 0.24583 versus 0.25170 on the later holdout. That observation did not change selection. The scores describe the supplied historical file and do not establish replay or commercial performance.
