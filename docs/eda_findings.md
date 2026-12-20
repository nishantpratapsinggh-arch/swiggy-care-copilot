# Exploratory Data Analysis Findings (Part A)

All statistics below are computed on the 4,000 deduplicated orders (`data/processed/orders_clean.csv`).

## (a) Five-Number Summary and Skewness
| Column | Min | Q1 | Median | Q3 | Max | Skewness |
| --- | --- | --- | --- | --- | --- | --- |
| order_value_inr | 95.0 | 245.0 | 311.0 | 429.0 | 8874.0 | 12.594 |
| delivery_distance_km | 0.4 | 2.4 | 3.7 | 5.4 | 14.0 | 1.065 |
| actual_delivery_min | 13.0 | 39.0 | 49.0 | 59.0 | 290.0 | 2.599 |
| restaurant_rating | 2.5 | 3.8 | 4.1 | 4.4 | 5.0 | -0.144 |

**Most Skewed Column:** `order_value_inr` (skewness = 12.594) is the most skewed because most orders cluster around typical meal prices (INR 250–800) while a long right tail of large orders and injected extreme values (up to INR 8874) pulls the distribution sharply to the right.

## (b) Outliers by the 1.5 x IQR Rule
| Column | Lower Fence | Upper Fence | Outlier Count |
| --- | --- | --- | --- |
| order_value_inr | -31.0 | 705.0 | 410 |
| delivery_distance_km | -2.1 | 9.9 | 105 |
| actual_delivery_min | 9.0 | 89.0 | 105 |
| restaurant_rating | 2.9 | 5.3 | 23 |

## (c) Numeric Correlations with `refund_requested` (Sorted by Absolute Value)
| Feature | Correlation with refund_requested |
| --- | --- |
| actual_delivery_min | 0.3323 |
| restaurant_rating | -0.12 |
| order_hour | 0.0784 |
| items_count | 0.0503 |
| avg_order_value_inr | 0.0366 |
| orders_last_90d | -0.0364 |
| customer_tenure_days | -0.0175 |
| delivery_distance_km | 0.0161 |
| promised_eta_min | 0.0143 |
| customer_age | -0.0072 |
| order_value_inr | 0.0032 |

## (d) Refund Rate by Group

### By `city_tier`
| city_tier | Orders | Refunds | Refund_Rate_Pct |
| --- | --- | --- | --- |
| Metro | 3183 | 320 | 10.05 |
| Tier-2 | 817 | 107 | 13.1 |

### By `payment_mode`
| payment_mode | Orders | Refunds | Refund_Rate_Pct |
| --- | --- | --- | --- |
| Card | 743 | 80 | 10.77 |
| Cash on Delivery | 694 | 84 | 12.1 |
| UPI | 2157 | 217 | 10.06 |
| Wallet | 406 | 46 | 11.33 |

### By `weather`
| weather | Orders | Refunds | Refund_Rate_Pct |
| --- | --- | --- | --- |
| Clear | 3230 | 314 | 9.72 |
| Rain | 770 | 113 | 14.68 |
