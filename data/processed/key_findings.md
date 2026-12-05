# Key findings

Analysis covers **61,319 images from 100 cameras over 7 days**, from 2026-08-25 06:00 through 2026-08-31 21:01.

## Traffic patterns
- Average detections peak at **17:00** (8.21 vehicles per image), excluding the sparsely sampled 21:00 hour.
- Cars are the largest detector class at **73.2%** of class detections. These are model detections, not calibrated traffic volume.

## Matched comparisons

- Rain vs. dry: camera/hour-matched mean is **0.24 lower vehicles per image** (-3.6%; camera-bootstrap 95% CI -0.32 to -0.17; 100 cameras, 1,346 matched camera-hour cells).
- Weekend vs. workday: camera/hour-matched mean is **1.43 lower vehicles per image** (-20.0%; camera-bootstrap 95% CI -1.64 to -1.24; 100 cameras, 1,500 matched camera-hour cells).
- Collection is uneven by day: **2026-08-27** has the fewest images (7,438) despite coverage from 100 cameras.

## External context and limits

- BMA total accidents have Spearman r=0.20 across 42 matched bins; this is a weak association, not evidence that higher camera counts cause more crashes.
- The strongest nearby Traffy feature is traffy_traffic_500m (Spearman r=0.19, 100 cameras). Complaints measure reporting as well as road conditions.
- This collection spans 06:00 to 21:00 on one week, with only two weekend days. The matched intervals describe camera-to-camera uncertainty, not variation across weeks; they do not establish causal effects or describe overnight and seasonal patterns.
