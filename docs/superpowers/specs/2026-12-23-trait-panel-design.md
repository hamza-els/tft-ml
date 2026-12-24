# Trait panel: board units and actions from the traits

Asked by Hamza, 2026-12-23: read the active traits; if 7 of 8 units are read well, the 8th follows by subtraction; and a
change of the traits between two frames tells which unit came or went. Speed is for later.

## What the panel shows
- Up to 9 rows, 53 px apart: active traits first (count in a box), then inactive ones ("1 / 2"), then "3+": how many more.
  So counts are exact for every trait shown, and the number of traits is known even when some are not shown.
- Each different champion counts once; a second copy changes nothing. An emblem adds its trait to its holder.
- With more than 10 items a second item column moves the panel 54 px right.
- 98 champions have 90 different trait sets. Same set: Elise/Shyvana, Kayn/Yone, Lee Sin/Wukong, Taric/Zac.

## Traits that don't simply count champions
| Trait | Rule |
|---|---|
| K/DA | adds up the star levels of its champions |
| Collab | another set of champions each game: not used to name a unit until learned for that game |
| Indie, Rising Star, Superstar | one champion, Seraphine, at three stages |
| Akali | two versions with different traits, one per game |

## Parts
1. `src/vision/trait_panel.py`: frame -> `{"traits": {name: count}, "more": n, "unread": rows}`. Names and digits by picture
   (templates cut from footage), no OCR. Stored by `read_units.py` as `traits_raw` on own-board planning frames.
2. `src/state/trait_fit.py`: board readings + panel -> the cheapest change of names that makes the counts right. A reading
   costs more to change the surer it is. Changes nothing when the panel is not fully read, when two different answers are
   about equally good, or when nothing fits.
3. `units.py` uses it on single frames, before smoothing. A confirmed board (counts right) makes its readings sure.
4. `actions.py`: the difference of two panels names the unit that went on or off the board.

## Test
Held-out unit model (never saw game_02 of any VOD), those games' labelled pictures: right before and after. The panel
itself: rows read and right by eye on random frames. Actions: proven share before and after on the 3 test games.

## As built (2026-12-23)

- The fit runs at the start of `clean_units`; `actions.py` doesn't correct anything from the panel, it only adds `traits` ("agree" / "against") and proves an open sale from the board. Tried and dropped: treating "the panel didn't move" as "nothing was bought": the panel can be ahead of the cleaned board (Seraphine for Zeri, LTMieHzCBSw/game_02 17202, a real swap).
- Added after looking at the held-out games: emblems not read (K'Sante with Manager; three Heartsteel at once in y9MEXIgsZhw/game_02), never renaming a reading of 0.9+ to a champion the model didn't think of (Lucian), choosing between equal answers by the boards around, and a unit named after standing there as `_unknown` is a reread, not a buy.
- Next: item templates for the Set 19 emblems (the holder is then known too), the missing trait names, speed.
