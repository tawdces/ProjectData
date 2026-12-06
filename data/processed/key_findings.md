# Key findings

Analysis covers **61,319 images from 100 cameras over 7 days**, from 2026-08-25 06:00 through 2026-08-31 21:01.

## Traffic patterns
- Average detections peak at **17:00** (8.21 vehicles per image), excluding the sparsely sampled 21:00 hour.
- Cars are the largest detector class at **73.2%** of class detections. These are model detections, not calibrated traffic volume.

## Matched comparisons

- Rain vs. dry: camera/hour-matched mean is **0.24 lower vehicles per image** (-3.6%; camera-bootstrap 95% CI -0.32 to -0.17; 100 cameras, 1,346 matched camera-hour cells).
- Weekend vs. workday: camera/hour-matched mean is **1.43 lower vehicles per image** (-20.0%; camera-bootstrap 95% CI -1.64 to -1.24; 100 cameras, 1,500 matched camera-hour cells).
- Collection is uneven by day: **2026-08-27** has the fewest images (7,438) despite coverage from 100 cameras.

## Count regression (exploratory)

- Negative binomial model of detections per camera/date/hour cell (10,374 cells, 100 cameras, 7 dates), with images per cell as exposure and camera and hour fixed effects. Overdispersion: Pearson dispersion 4.65 under Poisson vs. 1.13 under the negative binomial.
- Hourly precipitation > 0 mm (any_rain): rate ratio **0.997** (-0.3%; camera-clustered 95% CI 0.981 to 1.012); leaving out one date at a time gives 0.972 to 1.021.
- Saturday or Sunday vs. weekday (any_rain): rate ratio **0.782** (-21.8%; camera-clustered 95% CI 0.754 to 0.810); leaving out one date at a time gives 0.750 to 0.828.
- Hourly precipitation >= 1 mm (heavy_rain): rate ratio **0.991** (-0.9%; camera-clustered 95% CI 0.975 to 1.008); leaving out one date at a time gives 0.971 to 1.008.
- The interval reflects camera-to-camera noise only. With 7 dates, the weekend term rests on very few weekend days and rain is entangled with which days happened to be wet; treat these as exploratory until several more weeks are collected.

## Camera clusters

- K-means with k=4: silhouette 0.31; adjusted Rand index vs. the full-data grouping is 0.87 when dates are resampled (5th percentile 0.78) and 0.91 when 80% of cameras are reclustered (stable).
- Across k=2-8, the highest silhouette is 0.44 at k=2. On the usual scale (>0.70 strong, 0.51-0.70 reasonable, 0.26-0.50 weak, <=0.25 none), the chosen grouping has weak structure: the clusters summarise a continuum of camera profiles rather than sharply distinct types.
- Cluster 0: 14 cameras, 12.8 vehicles per image, overall peak 12:00 (morning peak 10:00, evening peak 17:00), weekend/workday ratio 0.82.
- Cluster 1: 27 cameras, 8.4 vehicles per image, overall peak 17:00 (morning peak 10:00, evening peak 17:00), weekend/workday ratio 0.80.
- Cluster 2: 32 cameras, 5.9 vehicles per image, overall peak 11:00 (morning peak 09:00, evening peak 17:00), weekend/workday ratio 0.82.
- Cluster 3: 27 cameras, 3.0 vehicles per image, overall peak 17:00 (morning peak 08:00, evening peak 17:00), weekend/workday ratio 0.70.

## Daily-shape clusters

- Clustering each camera's 06:00-20:59 profile divided by its own mean groups cameras by timing, not volume. The best silhouette is at k=3 (0.33, weak structure); adjusted Rand index 0.41 under date resampling and 0.55 under camera subsampling (unstable: the overall shapes are informative, but individual camera memberships are not reliable).
- Shape cluster 0: 17 cameras, peak 17:00 (morning 10:00, evening 17:00); 19-20h detections are 0.65x the 15-17h level; 6.1 vehicles per image; evening image luminance 102/255.
- Shape cluster 1: 79 cameras, peak 12:00 (morning 10:00, evening 16:00); 19-20h detections are 0.42x the 15-17h level; 7.1 vehicles per image; evening image luminance 96/255.
- Shape cluster 2: 4 cameras, peak 16:00 (morning 07:00, evening 16:00); 19-20h detections are 0.16x the 15-17h level; 2.9 vehicles per image; evening image luminance 101/255.
- Darkness check: across cameras, evening image luminance vs. the evening detection drop has Spearman r=0.12 (p=0.24, 100 cameras). Within the same camera and evening hour, brighter dates have slightly more detections (r=0.13, 2,100 sampled images). Darkness has a small effect on detection, but it does not explain which cameras drop most in the evening.

## Spatial patterns

- mean_vehicle_count: Moran's I 0.04 (chance expectation -0.01; permutation p=0.177, 5 nearest neighbours).
- traffy_total_500m: Moran's I 0.33 (chance expectation -0.01; permutation p=0.001, 5 nearest neighbours).
- traffy_traffic_500m: Moran's I 0.39 (chance expectation -0.01; permutation p=0.001, 5 nearest neighbours).
- 4 cameras sit in local high-traffic hotspots (local Moran's I, p<0.05; 0 cameras of any type remain significant after FDR correction); 2 of them are also in a traffy_total_500m complaint hotspot.
- Traffy features count complaints within a fixed radius, so nearby cameras share complaints and are spatially correlated by construction. BMA accident data is district/time aggregated and cannot locate crash hotspots.

## External context and limits

- BMA total accidents have Spearman r=0.20 across 42 matched bins; this is a weak association, not evidence that higher camera counts cause more crashes.
- The strongest nearby Traffy feature is traffy_traffic_500m (Spearman r=0.19, 100 cameras). Complaints measure reporting as well as road conditions.
- This collection spans 06:00 to 21:00 on one week, with only two weekend days. The matched intervals describe camera-to-camera uncertainty, not variation across weeks; they do not establish causal effects or describe overnight and seasonal patterns.
