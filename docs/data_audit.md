# Data Audit Report (Part A)

## 1. Environment & Raw Dataset Overview
- **Python:** 3.14.3
- **NumPy:** 2.5.5
- **pandas:** 3.1.2
- **Raw Orders Shape:** 4080 rows x 21 columns
- **Exact Duplicate Rows:** 80
- **Cleaned Orders Shape:** 4000 rows x 22 columns (unique `order_id`: 4000, missing values: 0)

## 2. Column Data Types and Missing Counts (Raw)
| Column | Data Type | Missing Values (Raw) |
| --- | --- | --- |
| order_id | str | 0 |
| customer_id | str | 0 |
| order_date | str | 0 |
| order_hour | int64 | 0 |
| city | str | 0 |
| city_tier | str | 0 |
| cuisine_category | str | 0 |
| membership_level | str | 0 |
| payment_mode | str | 0 |
| weather | str | 0 |
| items_count | int64 | 0 |
| order_value_inr | int64 | 0 |
| delivery_distance_km | float64 | 0 |
| promised_eta_min | int64 | 0 |
| actual_delivery_min | int64 | 0 |
| restaurant_rating | float64 | 169 |
| customer_age | float64 | 195 |
| customer_tenure_days | int64 | 0 |
| orders_last_90d | int64 | 0 |
| avg_order_value_inr | int64 | 0 |
| refund_requested | int64 | 0 |

## 3. Numeric Summary (Raw Orders)
| Statistic | order_hour | items_count | order_value_inr | delivery_distance_km | promised_eta_min | actual_delivery_min | restaurant_rating | customer_age | customer_tenure_days | orders_last_90d | avg_order_value_inr | refund_requested |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| count | 4080.0 | 4080.0 | 4080.0 | 4080.0 | 4080.0 | 4080.0 | 3911.0 | 3885.0 | 4080.0 | 4080.0 | 4080.0 | 4080.0 |
| mean | 17.283 | 3.589 | 397.344 | 4.132 | 36.512 | 50.958 | 4.084 | 40.798 | 557.574 | 10.913 | 370.72 | 0.107 |
| std | 3.78 | 1.584 | 370.4 | 2.369 | 9.917 | 18.84 | 0.492 | 13.889 | 293.422 | 5.775 | 184.174 | 0.309 |
| min | 10.0 | 1.0 | 95.0 | 0.4 | 15.0 | 13.0 | 2.5 | 18.0 | 3.0 | 1.0 | 156.0 | 0.0 |
| 25% | 14.0 | 2.0 | 244.75 | 2.4 | 29.0 | 39.0 | 3.7 | 28.0 | 417.75 | 5.0 | 262.0 | 0.0 |
| 50% | 18.0 | 3.0 | 312.0 | 3.7 | 35.0 | 49.0 | 4.1 | 41.0 | 588.0 | 13.0 | 298.5 | 0.0 |
| 75% | 20.0 | 5.0 | 430.0 | 5.4 | 42.0 | 59.0 | 4.4 | 53.0 | 755.0 | 15.0 | 355.0 | 0.0 |
| max | 23.0 | 9.0 | 8874.0 | 14.0 | 80.0 | 290.0 | 5.0 | 65.0 | 1309.0 | 22.0 | 963.0 | 1.0 |

## 4. Cleaning Decisions & Justifications
- **Duplicates:** Removed 80 exact duplicate rows keeping the first occurrence, yielding 4,000 unique orders.
- **Date Parsing:** Converted `order_date` from `DD-MM-YYYY` string to `datetime64[ns]` using `format='%d-%m-%Y'`.
- **Missing `restaurant_rating`:** Imputed with the **median (4.1)** because ratings are bounded (2.5–5.0) and slightly left-skewed; the median avoids pulling imputed values toward extreme low ratings.
- **Missing `customer_age`:** Imputed with the **median (41.0)** because it is robust to skewed distributions and keeps age values realistic.
- **High-Value Order Outliers (`is_high_value_order`):** Flagged 410 orders using the 1.5 x IQR rule instead of deleting them. Deleting them would be wrong because genuine large group/party orders (and high-value refund cases) occur in food delivery and carry real business risk.

## 5. Feature Engineering Notes (`src/features.py`)
- **`distance_band` Edges:** Manually binned `delivery_distance_km` using edges `[0, 2, 5, 8, 15]` with labels `['0-2 km', '2-5 km', '5-8 km', '8+ km']` (`include_lowest=True`), covering the full range (0.4 to 14.0 km) with zero missing values.
- **`membership_level_code` Ordinal Encoding:** Mapped `Basic -> 0`, `Silver -> 1`, `Gold -> 2`. Alphabetical integer encoding (`Basic=0, Gold=1, Silver=2`) would be wrong because it destroys the true loyalty progression by placing Gold below Silver, misleading linear and tree models about customer tier order.
- **No Scaling in Part A:** Feature scaling is deferred to Part B (inside model training, fitted only on the training split) to prevent data leakage from the test set into the scaler's mean and standard deviation. Note that the cleaning medians, IQR fences, and Part B customer segmentation statistics are computed on all rows by design, which is a known simplification.
