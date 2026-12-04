# Qualitative Closed-Loop Episode Trace on Held-Out `HOMER+` Test Day

> Note: Illustrative held-out active-routine episode (CPU deterministic trace from frozen seed-41 srf_flow checkpoint) showing cross-object belief update and physical travel saving over exact-marginal SRF-Shuffled.

- **Household / Test Day / Time**: `HouseholdA`, Held-Out Test Day `4`, Step `96` (`22:00`)
- **Query Family / Planner**: `coupled` (`Q = 6` target objects), `rate_greedy`
- **Ground-Truth Locations**: `{"food_chicken#1089": "fridge@dining_room#1006", "fryingpan#1117": "cupboard@dining_room#117", "chessboard#1034": "bookshelf@dining_room#124", "plate#1167": "cupboard@dining_room#117", "dry_pasta#1070": "cupboard@dining_room#117", "fork#1116": "sink@dining_room#120"}`
- **Modeled Travel Outcome**:
  - **`SRF (Ours, Flow)`**: **`13.75 m`** in **`4` furniture visits**
  - **`SRF-Shuffled` (exact same 1,024-draw single-object marginals!)**: **`31.25 m`** in **`5` furniture visits**
  - **Net Saving from Joint Routine Coupling Alone**: **`-17.50 m`** (`-1` furniture visits)

## Initial Single-Object Furniture Marginals (Identical in `SRF` and `SRF-Shuffled`!)
```json
{
  "food_chicken#1089": {
    "fridge@dining_room#1006": 0.9912,
    "kitchen_counter@dining_room#119": 0.0088
  },
  "fryingpan#1117": {
    "cupboard@dining_room#117": 0.5967,
    "sink@dining_room#120": 0.2871,
    "stove@dining_room#1002": 0.0693,
    "table@dining_room#114": 0.0469
  },
  "chessboard#1034": {
    "bookshelf@home_office#275": 0.6709,
    "bookshelf@dining_room#124": 0.2578,
    "table@dining_room#114": 0.0713
  },
  "plate#1167": {
    "cupboard@dining_room#117": 0.6436,
    "sink@dining_room#120": 0.2373,
    "kitchen_counter@dining_room#119": 0.0654,
    "table@dining_room#114": 0.0537
  },
  "dry_pasta#1070": {
    "cupboard@dining_room#117": 0.9814,
    "kitchen_counter@dining_room#119": 0.0186
  },
  "fork#1116": {
    "cupboard@dining_room#117": 0.5205,
    "sink@dining_room#120": 0.4561,
    "table@dining_room#114": 0.0234
  }
}
```

## Step-by-Step Trajectory: `SRF (Ours, Flow)`
### Visit 1: `hallway_hub` → `cupboard@dining_room#117` (`+5.25 m`, cum `5.25 m`)
- **Found here**: `['fryingpan#1117', 'plate#1167', 'dry_pasta#1070']` | **Ruled out here**: `['fork#1116']` | **Surviving joint particles**: `123/1024`
- **Updated Beliefs on Remaining Objects**:
```json
{
  "food_chicken#1089": {
    "fridge@dining_room#1006": 0.9912,
    "kitchen_counter@dining_room#119": 0.0088
  },
  "fryingpan#1117": {
    "FOUND_AT": "cupboard@dining_room#117"
  },
  "chessboard#1034": {
    "bookshelf@home_office#275": 0.6944,
    "bookshelf@dining_room#124": 0.2666,
    "table@dining_room#114": 0.039
  },
  "plate#1167": {
    "FOUND_AT": "cupboard@dining_room#117"
  },
  "dry_pasta#1070": {
    "FOUND_AT": "cupboard@dining_room#117"
  },
  "fork#1116": {
    "cupboard@dining_room#117": 0.0,
    "sink@dining_room#120": 0.9024,
    "table@dining_room#114": 0.0976
  }
}
```
### Visit 2: `cupboard@dining_room#117` → `sink@dining_room#120` (`+1.50 m`, cum `6.75 m`)
- **Found here**: `['fork#1116']` | **Ruled out here**: `[]` | **Surviving joint particles**: `110/1024`
- **Updated Beliefs on Remaining Objects**:
```json
{
  "food_chicken#1089": {
    "fridge@dining_room#1006": 0.9908,
    "kitchen_counter@dining_room#119": 0.0092
  },
  "fryingpan#1117": {
    "FOUND_AT": "cupboard@dining_room#117"
  },
  "chessboard#1034": {
    "bookshelf@home_office#275": 0.6798,
    "bookshelf@dining_room#124": 0.2775,
    "table@dining_room#114": 0.0428
  },
  "plate#1167": {
    "FOUND_AT": "cupboard@dining_room#117"
  },
  "dry_pasta#1070": {
    "FOUND_AT": "cupboard@dining_room#117"
  },
  "fork#1116": {
    "FOUND_AT": "sink@dining_room#120"
  }
}
```
### Visit 3: `sink@dining_room#120` → `fridge@dining_room#1006` (`+3.50 m`, cum `10.25 m`)
- **Found here**: `['food_chicken#1089']` | **Ruled out here**: `[]` | **Surviving joint particles**: `109/1024`
- **Updated Beliefs on Remaining Objects**:
```json
{
  "food_chicken#1089": {
    "FOUND_AT": "fridge@dining_room#1006"
  },
  "fryingpan#1117": {
    "FOUND_AT": "cupboard@dining_room#117"
  },
  "chessboard#1034": {
    "bookshelf@home_office#275": 0.6774,
    "bookshelf@dining_room#124": 0.2795,
    "table@dining_room#114": 0.0431
  },
  "plate#1167": {
    "FOUND_AT": "cupboard@dining_room#117"
  },
  "dry_pasta#1070": {
    "FOUND_AT": "cupboard@dining_room#117"
  },
  "fork#1116": {
    "FOUND_AT": "sink@dining_room#120"
  }
}
```
### Visit 4: `fridge@dining_room#1006` → `bookshelf@dining_room#124` (`+3.50 m`, cum `13.75 m`)
- **Found here**: `['chessboard#1034']` | **Ruled out here**: `[]` | **Surviving joint particles**: `31/1024`
- **Updated Beliefs on Remaining Objects**:
```json
{
  "food_chicken#1089": {
    "FOUND_AT": "fridge@dining_room#1006"
  },
  "fryingpan#1117": {
    "FOUND_AT": "cupboard@dining_room#117"
  },
  "chessboard#1034": {
    "FOUND_AT": "bookshelf@dining_room#124"
  },
  "plate#1167": {
    "FOUND_AT": "cupboard@dining_room#117"
  },
  "dry_pasta#1070": {
    "FOUND_AT": "cupboard@dining_room#117"
  },
  "fork#1116": {
    "FOUND_AT": "sink@dining_room#120"
  }
}
```

## Step-by-Step Trajectory: `SRF-Shuffled` (Independent Marginals Control)
### Visit 1: `hallway_hub` → `cupboard@dining_room#117` (`+5.25 m`, cum `5.25 m`)
- **Found here**: `['fryingpan#1117', 'plate#1167', 'dry_pasta#1070']` | **Ruled out here**: `['fork#1116']`
### Visit 2: `cupboard@dining_room#117` → `sink@dining_room#120` (`+1.50 m`, cum `6.75 m`)
- **Found here**: `['fork#1116']` | **Ruled out here**: `[]`
### Visit 3: `sink@dining_room#120` → `fridge@dining_room#1006` (`+3.50 m`, cum `10.25 m`)
- **Found here**: `['food_chicken#1089']` | **Ruled out here**: `[]`
### Visit 4: `fridge@dining_room#1006` → `bookshelf@home_office#275` (`+10.50 m`, cum `20.75 m`)
- **Found here**: `[]` | **Ruled out here**: `['chessboard#1034']`
### Visit 5: `bookshelf@home_office#275` → `bookshelf@dining_room#124` (`+10.50 m`, cum `31.25 m`)
- **Found here**: `['chessboard#1034']` | **Ruled out here**: `[]`
