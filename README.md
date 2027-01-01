# Ember & Bun: how the film and page are made

## Test it here: https://kapilkumardev.github.io/Ember-and-Bun/

One Blender scene, one choreography (`pose(f)` in `film.py`), 384 frames. Nothing is keyframed by hand: change a number in `film.py`, render again.

| Clip | Frames | Driven by |
|---|---|---|
| A: float, then drop | 0–107 | time, on load |
| B: sauce, then exploded view | 108–263 | scroll |
| C: close, then cheese pour | 264–383 | scroll |

## Change words, scroll distances, labels
Edit them straight in `Ember & Bun.html`: all the copy, `KEYS` (scroll distance to frame), `LABELS` and `NAMES` sit at the top, before the packed film. `page.html` is the same page without the film; `pack.py` joins it to freshly rendered frames.

## Render again (Blender 5.3)
Keep the scripts in `src/`, the maps in `tex/`, the fonts in `web/`.
1. `blender -b -P src/build.py` makes `film.blend`
2. `blender -b film.blend -P src/film.py -- --mode env`, then `python3 src/cheese.py` makes the cheese pour
3. `src/render.sh OUT 64` renders wide, phone and line-up on an NVIDIA GPU (about 20 minutes)
4. `python3 src/pack.py OUT "Ember & Bun.html"` packs the single-file page

`textures.py` cut the maps from the original photographs.

## Assets and licences
All CC0 (public domain) unless noted.
- Tomato slices: photograph "Cross section of Cherry Nebula tomato 2017 F" by Fructibus, Wikimedia Commons, CC0
- Onion ring crust: photograph "Onion rings - Honest Burgers 2025-07-21" by Onthewings, Wikimedia Commons, CC0
- Pickle slices: scan "FoodCrossSectionSet002", ambientCG, CC0
- Bun crust detail: scan "hamburger_buns", Poly Haven, CC0
- Board and plinths: scan "dark_wood", Poly Haven, CC0
- Studio reflections: HDRI "brown_photostudio_02", Poly Haven, CC0
- Fonts: Anton and Barlow Condensed, SIL Open Font License (free to use and embed)
- Everything else (beef, cheese, lettuce, bun shape, sauce, bottle, set) is modelled for this film in `build.py`.
