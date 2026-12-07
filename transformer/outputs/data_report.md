# Data report (CGMacros after preprocessing)

- **45 participants**, followed for a median of 10.6 days (range 7.2–19.2); 141,302 five-minute steps.
- **Glucose (Dexcom G6, native 5 min):** 90% of steps have a glucose value (the release is pre-interpolated to 1 min; gaps > 15 min left empty here); median 131 mg/dL; 85% of readings in 70–180 mg/dL.
- **Wearables:** heart rate recorded 87% of the time, activity calories 92%, METs 71%; 11 participants have no METs at all.
- **Meals:** 1,699 logged meals, median 38 per participant, median 50 g carbs (values above 200 g capped).
- **Pretraining data (GlucoFM-Bench without CGMacros):** 484 people, 2,746,149 glucose readings, glucose only.

| Group | n | Median age | Median BMI | Median A1c | Median glucose | Time in 70–180 |
|---|---|---|---|---|---|---|
| healthy | 15 | 40 | 25.8 | 5.3 | 118 | 96% |
| prediabetes | 16 | 54 | 32.8 | 6.0 | 129 | 90% |
| t2d | 14 | 52 | 30.6 | 7.1 | 155 | 68% |

Figures: `figures/data_coverage.png`, `figures/data_glucose_by_group.png`, `figures/data_meals.png`, `figures/data_example_day.png`.
