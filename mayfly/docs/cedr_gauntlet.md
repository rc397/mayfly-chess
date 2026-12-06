# MayFly v7 against six engines from the CEDR list

Between 5 and 6 December 2026, MayFly v7 played 240 games against six open source engines from the CEDR rating list
published by Chess Engines Diary on 1 November 2026. It scored 150.5 points out of 240 (62.7%), with 86 wins, 129
draws and 25 losses. Fitted to the opponents' CEDR ratings, that is a rating of 3793 on CEDR's scale, with a 95%
interval of 3746 to 3841. A rating of 3793 would put MayFly at about 47th place on that list.

This is our own test and not a CEDR rating. CEDR did not play these games and MayFly is not on their list. We played
them on our own computer under conditions chosen to match CEDR's as closely as we could. Future versions of MayFly
will play the same 240 games so that their results can be compared directly.

## How the games were played

All games ran on one desktop computer with an Intel Core i7 14700F processor and an NVIDIA GeForce RTX 5070 Ti
graphics card. MayFly ran on the graphics card, with the same engine and settings its Lichess bot uses. Each opponent
ran on the processor with one thread, a 128 MB hash table and Syzygy tablebases, pinned to its own performance core.
No engine pondered.

Every engine searched a fixed amount per move instead of playing on a clock. CEDR plays at 3 minutes plus 3 seconds a
move, which comes to about 6 seconds a move over a 60 move game. CEDR tests on a laptop with an AMD Ryzen 9 6900HX,
and our processor is about 1.29 times as fast per core going by PassMark's single thread scores (4,341 against
3,372). We measured each opponent's speed on one core of our machine, divided it by 1.29 and multiplied by 6 seconds,
which gave each opponent a fixed number of nodes per move. MayFly was given the number of visits its search reaches in
6 seconds on the RTX 5070 Ti, measured on eight positions, which came to 50,185 visits a move. CEDR does not publish
how many threads each engine gets, so we assumed one. With fixed budgets the number of games played at once changes
only the speed of play and not its strength, so three games ran side by side.

The games started from 20 positions drawn at random from Stockfish's UHO_Lichess_4852_v1 opening book. In each of
these positions one side is already about a pawn better, which leaves fewer draws than balanced openings would.
Going by Stockfish 19 at depth 24, twelve of the 20 favour White and eight favour Black. MayFly played each position
twice against every opponent, once with each colour, for 40 games per opponent.

A game ended by the rules of chess, by the tablebases once six or fewer pieces were left, or by adjudication. When
both engines reported six pawns or more for the same side over six plies in a row, Stockfish 19 checked the position
for 5 seconds and the game was scored as a win if it agreed. After ply 120, when both engines stayed within 0.15
pawns of level for ten plies, Stockfish 19 checked again and the game was scored as a draw if it agreed. A game that
reached 400 plies was scored as a draw, which happened once.

The rating is the maximum likelihood fit of MayFly's results against the six opponents' published CEDR ratings.

## Results

| Opponent | CEDR rating | Nodes a move | Won | Drawn | Lost | Points | Score | Performance |
|---|---|---|---|---|---|---|---|---|
| [Leorik](https://github.com/lithander/Leorik) 3.2.1 | 3513 | 13,408,016 | 21 | 19 | 0 | 30.5 | 76.3% | 3716 |
| [Marvin](https://github.com/bmdanielsson/marvin-chess) 6.3.0 | 3534 | 9,215,123 | 22 | 16 | 2 | 30 | 75.0% | 3725 |
| [Clarity](https://github.com/Vast342/Clarity) 8.0.0 | 3701 | 10,067,787 | 16 | 18 | 6 | 25 | 62.5% | 3790 |
| [Avalanche](https://github.com/SnowballSH/Avalanche) 5.0.0 | 3730 | 10,929,423 | 12 | 23 | 5 | 23.5 | 58.8% | 3792 |
| [Renegade](https://github.com/pkrisz99/Renegade) 1.3.1 | 3807 | 7,229,082 | 9 | 26 | 5 | 22 | 55.0% | 3842 |
| [Berserk](https://github.com/jhonnold/berserk) 14 | 3852 | 10,656,841 | 6 | 27 | 7 | 19.5 | 48.8% | 3843 |
| All six | | | 86 | 129 | 25 | 150.5 | 62.7% | 3793 |

The performance column is the rating that each score would give on its own. Each rests on only 40 games, so the
single opponent figures are rough. They do follow a pattern, though. MayFly lost only two of 80 games to the two
weakest engines but drew 35 of them, and its performance was higher against the stronger engines than against the
weaker ones.

## Colour and the side of the opening

With White MayFly scored 68.3% (53 wins, 58 draws, 9 losses) and with Black 57.1% (33 wins, 71 draws, 16 losses).
The colour matters much less than the side of the opening it was given, because eight of the 20 openings favour
Black.

| MayFly had | Games | Won | Drawn | Lost | Score |
|---|---|---|---|---|---|
| the better side of the opening | 120 | 83 | 36 | 1 | 84.2% |
| the worse side of the opening | 120 | 3 | 93 | 24 | 41.3% |

With the better side it scored 86.1% as White and 81.3% as Black. With the worse side it scored 41.7% as White and
41.0% as Black. All nine losses with White came from openings that favour Black, and 31 of the 33 wins with Black
came from openings that favour Black.

Each position was played twice against each opponent, so the 240 games form 120 pairs. MayFly never lost both games
of a pair. It won both three times, scored one and a half points 69 times, one point 34 times and half a point 14
times.

## What the games show

MayFly lost only once in 120 games with the better side, but it drew 36 of them. In 13 of all the drawn games its
own evaluation reached two pawns or more in its favour at some point. In one game against Renegade it stayed more
than a pawn ahead by its own count for about 195 moves before the game reached the 400 ply limit. MayFly's own
evaluation tends to run high in long endgames, so not every one of these was a real winning chance, but turning
advantages into wins is the clearest place for MayFly to gain strength.

With the worse side MayFly held 93 of 120 games to a draw and won three. Its losses came almost entirely from
positions that started against it.

## The games

All 240 games are in [cedr_gauntlet_v7.pgn](cedr_gauntlet_v7.pgn). Each game records its starting position, both
engines with their budgets, the result and how the game ended. The Termination tag reads rules, tablebase, or cap
for the 400 ply limit, or stockfish followed by Stockfish 19's evaluation in centipawns from White's side when the
game was adjudicated. The Opening tag gives the opening's number in the table below, after the letters UHO.

Everything in this report can be checked against that file. The rating can be recomputed with any rating tool by
holding the six opponents at their CEDR ratings.

## The openings

Stockfish 19 evaluated each starting position to depth 24 with four threads. With more than one thread these
figures can vary a little from run to run. The last two columns are MayFly's points from the six games it played
from that position with each colour, one against each opponent.

| Opening | Starting position | Favours | Stockfish 19, pawns | MayFly with White | MayFly with Black |
|---|---|---|---|---|---|
| 78 | `rn1qkb1r/1bpp1ppp/p3p1n1/1p6/1P1P4/P4NP1/2P1PPBP/RNBQK2R w KQkq - 1 7` | White | 0.97 | 5.5 of 6 | 2.5 of 6 |
| 138 | `rnbq1rk1/ppp1bppp/4pn2/3p4/2PP1B2/3BPN2/PP1N1PPP/R2QK2R w KQ - 1 8` | White | 0.94 | 5.5 of 6 | 2.5 of 6 |
| 174 | `rn2kbnr/pp2qpp1/2p4p/3p4/3P2b1/2N1BN2/PPP1BPPP/R2QK2R w KQkq - 0 8` | White | 0.93 | 5.5 of 6 | 1.5 of 6 |
| 287 | `r1bqk1nr/ppp1bppp/2n1p3/3P2N1/5P2/8/PPPP2PP/RNBQKB1R b KQkq - 0 5` | Black | 1.07 | 2.5 of 6 | 5.5 of 6 |
| 290 | `rnbqkb1r/ppp4p/7p/3p1p2/3Pp3/2P5/PP1NPPP1/R2QKBNR b KQkq - 1 7` | Black | 0.99 | 3.5 of 6 | 4.5 of 6 |
| 304 | `rn1qk1nr/pbp2pp1/1p1ppb1p/8/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w kq - 2 8` | White | 1.07 | 5.5 of 6 | 3 of 6 |
| 338 | `r1bqk1nr/pp2bppp/2n1p3/2p5/3PNP2/5N2/PPP3PP/R1BQKB1R b KQkq - 0 8` | Black | 0.92 | 2 of 6 | 4 of 6 |
| 395 | `rnbqk2r/p1p1npb1/1p2p1pp/3pP3/3P4/2P1BN2/PP1Q1PPP/RN2KB1R w KQkq - 0 8` | White | 0.95 | 5 of 6 | 2.5 of 6 |
| 470 | `rnb1k2r/ppppqpbp/6p1/4P3/8/2P5/PBP1BPPP/R2QK1NR w KQkq - 2 8` | Black | 0.84 | 2.5 of 6 | 5 of 6 |
| 478 | `rnb1k1nr/pp2bppp/1qp1p3/3p2B1/3P4/2N5/PPPQPPPP/2KR1BNR w kq - 2 6` | White | 1.19 | 5 of 6 | 2.5 of 6 |
| 510 | `rnbqk1nr/ppppppbp/6p1/4P3/3P4/5N1P/PPP2PP1/RNBQKB1R b KQkq - 2 5` | White | 0.74 | 5.5 of 6 | 2.5 of 6 |
| 660 | `r2qkb1r/pp3ppp/2n1pn2/3p4/6b1/2P2P2/PPBP2PP/RNBQK1NR b KQkq - 0 8` | Black | 0.91 | 2 of 6 | 5 of 6 |
| 930 | `rn1qkbnr/1b1p1p2/p1p1p2p/1p2P1p1/3P4/P4N2/BPP2PPP/RNBQK2R w KQkq - 0 8` | White | 1.05 | 5 of 6 | 2.5 of 6 |
| 1695 | `rn1qk2r/pppbp1bp/3p1np1/3P1p2/2P5/2N2NP1/PP2PPBP/R1BQ1RK1 b kq - 2 8` | White | 0.93 | 5 of 6 | 3 of 6 |
| 1815 | `rnbqk2r/1ppp1pp1/5n2/p1b1p2p/4P3/P2P4/BPP2PPP/RNBQK1NR w KQkq - 0 6` | White | 0.92 | 5 of 6 | 3 of 6 |
| 1825 | `r1bqkb1r/ppp2ppp/5n2/3p4/3n4/3B1Q1N/PPPP1PPP/RNB2RK1 w kq - 6 7` | Black | 1.25 | 2 of 6 | 5 of 6 |
| 1848 | `rnbqkb1r/pp4pp/5n2/3pp3/8/P3PN2/1P3PPP/RNBQKB1R w KQkq - 2 8` | White | 1.05 | 4.5 of 6 | 2 of 6 |
| 1902 | `rn1q1rk1/ppp2ppp/3bpn2/3p1b2/1P1P4/P1N1P3/2P1NPPP/R1BQKB1R w KQ - 1 7` | Black | 0.95 | 2.5 of 6 | 4.5 of 6 |
| 1957 | `r2qkbnr/pb2pp1p/1p1p2p1/2nP4/2P5/8/PPB1NPPP/RNBQK2R w KQkq - 0 9` | White | 1.28 | 5 of 6 | 2 of 6 |
| 1980 | `r1bqk2r/pp2bppp/2n1pn2/2pp4/2P5/P2BPN1P/1PQP1PP1/RNB1K2R b KQkq - 4 7` | Black | 1.28 | 3 of 6 | 5.5 of 6 |

## Thanks

Thanks to the authors of Leorik, Marvin, Clarity, Avalanche, Renegade and Berserk for publishing their engines, and
to Chess Engines Diary for keeping the CEDR list.
