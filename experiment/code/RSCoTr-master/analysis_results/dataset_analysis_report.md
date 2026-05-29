# Dataset Analysis Report

## 1. AID Dataset (Scene Classification)
- **Total Images**: 1980
- **Class Distribution**:
| Class | Train | Val | Test | Total |
|-------|-------|-----|------|-------|
| Airport | 51 | 11 | 4 | 66 |
| BareLand | 47 | 11 | 8 | 66 |
| BaseballField | 53 | 7 | 6 | 66 |
| Beach | 46 | 13 | 7 | 66 |
| Bridge | 43 | 13 | 10 | 66 |
| Center | 47 | 13 | 6 | 66 |
| Church | 48 | 12 | 6 | 66 |
| Commercial | 47 | 13 | 6 | 66 |
| DenseResidential | 42 | 16 | 8 | 66 |
| Desert | 47 | 10 | 9 | 66 |
| Farmland | 41 | 17 | 8 | 66 |
| Forest | 50 | 13 | 3 | 66 |
| Industrial | 44 | 14 | 8 | 66 |
| Meadow | 54 | 7 | 5 | 66 |
| MediumResidential | 38 | 20 | 8 | 66 |
| Mountain | 44 | 13 | 9 | 66 |
| Park | 46 | 14 | 6 | 66 |
| Parking | 39 | 19 | 8 | 66 |
| Playground | 46 | 13 | 7 | 66 |
| Pond | 46 | 7 | 13 | 66 |
| Port | 45 | 17 | 4 | 66 |
| RailwayStation | 46 | 17 | 3 | 66 |
| Resort | 44 | 16 | 6 | 66 |
| River | 51 | 9 | 6 | 66 |
| School | 50 | 14 | 2 | 66 |
| SparseResidential | 45 | 16 | 5 | 66 |
| Square | 49 | 8 | 9 | 66 |
| Stadium | 42 | 17 | 7 | 66 |
| StorageTanks | 42 | 18 | 6 | 66 |
| Viaduct | 53 | 8 | 5 | 66 |

![AID Distribution](aid_distribution.png)

## 2. DOTA Dataset (Object Detection)
- **Total Images**: 2422
- **Total Instances**: 349675
- **Split Info**: Train: 1695 imgs, Val: 484 imgs, Test: 243 imgs
- **Class Instance Distribution**:
| Class | Train | Val | Test | Total |
|-------|-------|-----|------|-------|
| airport | 295 | 72 | 43 | 410 |
| baseball-diamond | 816 | 111 | 38 | 965 |
| basketball-court | 511 | 133 | 67 | 711 |
| bridge | 2228 | 597 | 218 | 3043 |
| container-crane | 127 | 136 | 7 | 270 |
| ground-track-field | 535 | 108 | 41 | 684 |
| harbor | 6336 | 1615 | 951 | 8902 |
| helicopter | 542 | 144 | 44 | 730 |
| helipad | 103 | 2 | 1 | 106 |
| large-vehicle | 19990 | 5778 | 4173 | 29941 |
| plane | 7038 | 2572 | 1755 | 11365 |
| roundabout | 640 | 154 | 91 | 885 |
| ship | 35181 | 12633 | 6539 | 54353 |
| small-vehicle | 144092 | 45161 | 30077 | 219330 |
| soccer-ball-field | 423 | 116 | 34 | 573 |
| storage-tank | 6841 | 2893 | 883 | 10617 |
| swimming-pool | 2224 | 196 | 810 | 3230 |
| tennis-court | 2500 | 696 | 364 | 3560 |

![DOTA Distribution](dota_distribution.png)

## 3. LoveDA Dataset (Semantic Segmentation)
- **Total Images**: 2000
- **Split Info**: Train: 1400, Val: 400, Test: 200

![LoveDA Splits](loveda_split_counts.png)

![LoveDA Pixel Distribution](loveda_pixel_distribution.png)
