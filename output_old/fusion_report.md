# Fusion report (step 9)

This step **lines up** both modalities and the label for each road segment: one row per (location, lane, seg_end) holding the Class 1 IRI label, the Class 3 vibration features and the Class 1 image embedding. It does **not** combine the features into one model input; feature-level fusion happens in step 10 (concatenation and PCA) and steps 14-15 (attention).

## (a) Column groups and their sources

| Column group | Columns | Source | Source file (10 m / 100 m) | Joined how | Join key |
|---|---|---|---|---|---|
| Key | location, lane, seg_end | both | join key / join key | - | location, lane, seg_end |
| Segment info | survey, direction, seg_lat, seg_lon | Class 1 (daytime survey) | class1_10m.parquet / class1_100m.parquet | inner join | location, lane, seg_end |
| Label (target) | iri, iri_lwp, iri_rwp | Class 1 (daytime survey) | class1_10m.parquet / class1_100m.parquet | inner join | location, lane, seg_end |
| Label quality | quality, lwp_quality, rwp_quality, low_quality_flag | Class 1 (daytime survey) | class1_10m.parquet / class1_100m.parquet | inner join | location, lane, seg_end |
| Road attributes | surface, survey_speed_kmh, grade, curvature, cross_slope | Class 1 (daytime survey) | class1_10m.parquet / class1_100m.parquet | inner join | location, lane, seg_end |
| Vibration features | mag_mean, mag_std, mag_rms ... mag_dwt_D1_energy (29 columns) | Class 3 (phone) | vib_features_10m.parquet / vib_features_100m.parquet | start table | location, lane, seg_end |
| Vibration context | speed_mean_ms, speed_quality_ratio, n_readings ... fft_frames (9 columns) | Class 3 (phone) | vib_features_10m.parquet / vib_features_100m.parquet | start table | location, lane, seg_end |
| Image link | image_frame, image_path | Class 1 (daytime images) | image_links.csv / image_links.csv | left join (100 m: count of 10 m images averaged) | location, lane, seg_end |
| Image features | img_0, img_1, img_2 ... has_image (1281 columns) | Class 1 (daytime images) | img_embeddings.parquet / img_embeddings.parquet | left join (100 m: mean of its ten 10 m embeddings) | location, lane, seg_end (via image_path) |
| Derived here | segment_m, section_id | derived in step 9 | - / - | computed | location, lane, seg_end |

## (b) Row counts after each step

| resolution | step | rows | note |
|---|---|---|---|
| 10 m | 1. vibration features (Class 3) | 2728 | 29 features, 9 lanes |
| 10 m | 2. INNER JOIN Class 1 labels | 2725 | 3 vibration rows had no label |
| 10 m | 3. remove invalid IRI | 2685 | removed 40 (iri_cap 24, quality_0 11, bridge 5) |
| 10 m | 4. LEFT JOIN image embeddings | 2685 | 2683 with image, 2 without |
| 10 m | 5. add section_id | 2685 | 82 spatial blocks |
| 10 m | 6. checks passed | 2685 | 1 row per key; 1 IRI per row = Class 1 value; every column from its own source |
| 100 m | 1. vibration features (Class 3) | 278 | 29 features, 9 lanes |
| 100 m | 2. INNER JOIN Class 1 labels | 270 | 8 vibration rows had no label |
| 100 m | 3. remove invalid IRI | 264 | removed 6 (quality_0 4, iri_cap 2) |
| 100 m | 4. LEFT JOIN image embeddings | 264 | 264 with image, 0 without |
| 100 m | 5. add section_id | 264 | 75 spatial blocks |
| 100 m | 6. checks passed | 264 | 1 row per key; 1 IRI per row = Class 1 value; every column from its own source |

Rows without a label (dropped in steps 2-3):

| resolution | reason | rows |
|---|---|---|
| 10 m | seg_end outside the lane's surveyed chainage | 3 |
| 10 m | invalid IRI: iri_cap | 24 |
| 10 m | invalid IRI: quality_0 | 11 |
| 10 m | invalid IRI: bridge | 5 |
| 100 m | seg_end outside the lane's surveyed chainage | 8 |
| 100 m | invalid IRI: quality_0 | 4 |
| 100 m | invalid IRI: iri_cap | 2 |

Rows without an image (kept, has_image = False):

| resolution | reason | rows |
|---|---|---|
| 10 m | no start row (first segment or gap) | 2 |

Final: 10 m = 2,685 rows (2,683 with image); 100 m = 264 rows (264 with image).

## (c) Three example rows (10 m) and where each value came from

**Example 1: location 1, lane L1, segment ending at 20 m**

| Column | Value | Source | From file |
|---|---|---|---|
| location | 1 | both | join key |
| lane | L1 | both | join key |
| seg_end | 20 | both | join key |
| survey | LOCATION1_SIANG_L1 | Class 1 (daytime survey) | class1_10m.parquet |
| iri | 22.1100 | Class 1 (daytime survey) | class1_10m.parquet |
| iri_lwp | 25.9500 | Class 1 (daytime survey) | class1_10m.parquet |
| quality | 31 | Class 1 (daytime survey) | class1_10m.parquet |
| surface | unknown | Class 1 (daytime survey) | class1_10m.parquet |
| mag_rms | 0.3070 | Class 3 (phone) | vib_features_10m.parquet |
| mag_band_3_6_share | 0.4093 | Class 3 (phone) | vib_features_10m.parquet |
| z_rms | 0.2874 | Class 3 (phone) | vib_features_10m.parquet |
| speed_mean_ms | 2.6591 | Class 3 (phone) | vib_features_10m.parquet |
| n_readings | 56 | Class 3 (phone) | vib_features_10m.parquet |
| alignment_error_m | 2.8470 | Class 3 (phone) | vib_features_10m.parquet |
| image_frame | LOCATION1_SIANG_L1-ROW-0-00001.jpg | Class 1 (daytime images) | image_links.csv |
| img_0 | -0.0108 | Class 1 (daytime images) | img_embeddings.parquet |
| img_1279 | -0.0877 | Class 1 (daytime images) | img_embeddings.parquet |
| has_image | True | Class 1 (daytime images) | img_embeddings.parquet |
| section_id | loc1_59403_-3880 | derived in step 9 | - |

**Example 2: location 2, lane L1, segment ending at 2660 m**

| Column | Value | Source | From file |
|---|---|---|---|
| location | 2 | both | join key |
| lane | L1 | both | join key |
| seg_end | 2660 | both | join key |
| survey | LOCATION2_SIANG_L1 | Class 1 (daytime survey) | class1_10m.parquet |
| iri | 8.9500 | Class 1 (daytime survey) | class1_10m.parquet |
| iri_lwp | 8.2200 | Class 1 (daytime survey) | class1_10m.parquet |
| quality | 100 | Class 1 (daytime survey) | class1_10m.parquet |
| surface | unknown | Class 1 (daytime survey) | class1_10m.parquet |
| mag_rms | 0.5144 | Class 3 (phone) | vib_features_10m.parquet |
| mag_band_3_6_share | 0.2296 | Class 3 (phone) | vib_features_10m.parquet |
| z_rms | 0.5961 | Class 3 (phone) | vib_features_10m.parquet |
| speed_mean_ms | 5.6294 | Class 3 (phone) | vib_features_10m.parquet |
| n_readings | 47 | Class 3 (phone) | vib_features_10m.parquet |
| alignment_error_m | 5.2478 | Class 3 (phone) | vib_features_10m.parquet |
| image_frame | LOCATION2_SIANG_L1-ROW-0-00265.jpg | Class 1 (daytime images) | image_links.csv |
| img_0 | -0.1999 | Class 1 (daytime images) | img_embeddings.parquet |
| img_1279 | -0.0420 | Class 1 (daytime images) | img_embeddings.parquet |
| has_image | True | Class 1 (daytime images) | img_embeddings.parquet |
| section_id | loc2_59497_-3849 | derived in step 9 | - |

**Example 3: location 4, lane R2, segment ending at 1460 m**

| Column | Value | Source | From file |
|---|---|---|---|
| location | 4 | both | join key |
| lane | R2 | both | join key |
| seg_end | 1460 | both | join key |
| survey | LOCATION4_SIANG_R2 | Class 1 (daytime survey) | class1_10m.parquet |
| iri | 8.5600 | Class 1 (daytime survey) | class1_10m.parquet |
| iri_lwp | 8.1800 | Class 1 (daytime survey) | class1_10m.parquet |
| quality | 100 | Class 1 (daytime survey) | class1_10m.parquet |
| surface | unknown | Class 1 (daytime survey) | class1_10m.parquet |
| mag_rms | 0.8982 | Class 3 (phone) | vib_features_10m.parquet |
| mag_band_3_6_share | 0.3232 | Class 3 (phone) | vib_features_10m.parquet |
| z_rms | 0.5843 | Class 3 (phone) | vib_features_10m.parquet |
| speed_mean_ms | 10.1212 | Class 3 (phone) | vib_features_10m.parquet |
| n_readings | 38 | Class 3 (phone) | vib_features_10m.parquet |
| alignment_error_m | 1.4665 | Class 3 (phone) | vib_features_10m.parquet |
| image_frame | LOCATION4_SIANG_R2-ROW-0-00145.jpg | Class 1 (daytime images) | image_links.csv |
| img_0 | 0.0358 | Class 1 (daytime images) | img_embeddings.parquet |
| img_1279 | 0.0050 | Class 1 (daytime images) | img_embeddings.parquet |
| has_image | True | Class 1 (daytime images) | img_embeddings.parquet |
| section_id | loc4_59474_-3839 | derived in step 9 | - |

## (d) Join diagram

```
 Class 3 phone (steps 2,5,6,7)          Class 1 daytime survey (step 3)        Class 1 daytime images (step 8)
 vib_features_{r}m.parquet              class1_{r}m.parquet                    image_links.csv + img_embeddings.parquet
 one row per (location,lane,seg_end)    one row per (location,lane,seg_end)    (location,lane,seg_end) -> image_path -> img_0..1279
            |                                      |                                      |
            | 1. start table                       |                                      |
            v                                      |                                      |
   [ vibration features ] --- 2. INNER JOIN ------+  on (location, lane, seg_end)         |
            |                  (no label -> row dropped)                                  |
            v                                                                             |
   [ + IRI label, quality, road attributes ]                                              |
            |                                                                             |
            | 3. FILTER invalid IRI (cap 30 / quality 0 / bridge)                         |
            v                                                                             |
   [ valid labelled rows ] ------------ 4. LEFT JOIN on (location, lane, seg_end) -------+
            |                             (no image -> kept, has_image = False;
            |                              100 m = mean of its ten 10 m embeddings)
            v
   [ + image embedding, has_image ] -- 5. section_id (200 m block) -- 6. checks
            v
   fused_{r}m.parquet : one row = one road segment = label + vibration + image
```
