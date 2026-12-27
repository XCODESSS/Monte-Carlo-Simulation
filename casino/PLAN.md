# The Stock Table: plan

A casino table where the bet is "where will this stock be in a month?".
It teaches Monte Carlo to people who don't like maths, by letting them play against it.

## One round (about 10 seconds)
1. The player picks one of 10 real stocks, or random. The date stays secret. Prices are the stock's own, adjusted for splits and dividends.
2. Monte Carlo runs 10,000 futures and turns them into odds for each price zone.
3. The player puts fake chips on zones, or on Up, Down, Calm or Wild.
4. Deal: the futures fan out, then the **real** price walks across, day by day.
5. The player can cash out at any time. The offer comes from a new simulation each day.
6. The date is revealed.

Results are never rigged: they are history.

## Casino techniques used, and how the site owns up to them
Each one works on the player first. The first time it happens, the player wins a card explaining it.

| Technique | In the game |
|---|---|
| Near miss | "Missed by 0.4" (only when true) |
| Loss disguised as a win | Coins and sound even if less came back than was bet |
| Feeling of control | Cash out button |
| Mystery reward | Bonus chips at random times |
| Free chips | Refill when broke |
| Streak board | Past results on show, though they predict nothing |
| No clock | Time played only appears on the receipt |
| Status | Ranks unlock bigger chips and new felt |

Maths cards: the futures, the odds, the house edge, wild weeks (GARCH), when the model misses, cash-out value.

The end screen is the big lesson: Monte Carlo run on the player. 1,000 copies of you place the same bets.

## Left out on purpose
Rigged results, faked near misses, invented "other players", real money, sign-ups, guilt pop-ups.

## Files
- `engine.js`: GARCH fit, simulation, odds, settlement (no page code, runs in Node)
- `app.js`, `style.css`, `index.html`: the table
- `data.js`: ten years of prices for 10 stocks, copied from the marble machine
- `tests/`: engine tests and a check of the odds against history
