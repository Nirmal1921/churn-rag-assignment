# CHURN ANALYSIS INSIGHTS

## Key Patterns
The dataset has a notable imbalance (6.59:1) with about 13% of customers churning. What caught my attention was the temporal drift - churn rates fluctuate between 10.5% and 16.7% across months, with December 2024 showing a concerning spike. This suggests something changed recently that we need to investigate.

Non-premium users are churning at much higher rates (15.4% vs 11.0%). There's also a clear pattern with inactive users - those who haven't logged in for 80+ days are the ones leaving.

## Model Performance
I trained a Logistic Regression model with class balancing that achieved an AUC-PR of 0.2837. While this might seem modest, it's actually 115% better than random guessing, which is solid for such an imbalanced problem. The model does a decent job identifying at-risk customers.

## Top Predictive Features
Premium status is by far the strongest signal (0.4505), followed by support tickets (0.1445). The other features like channel, region, and login recency have weaker but still meaningful impacts.

## Business Recommendation
We should focus on converting non-premium users to premium plans, particularly those in LATAM and using Retail channels who've submitted multiple support tickets. This segment has the highest risk. Also, keep an eye on that December spike - we might need to retrain the model soon if this trend continues.