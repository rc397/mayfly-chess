# MayFly v7 against ten top engines from the CEDR list

Between 11 and 13 December 2026, MayFly v7 played 400 games against ten engines from the top twenty of the CEDR
rating list published by Chess Engines Diary on 1 December 2026, Stockfish among them. It scored 168 points out of 400
(42.0%), with 59 wins, 218 draws and 123 losses. Fitted to the opponents' CEDR ratings, that is a rating of 3876 on
CEDR's scale, with a 95% interval of 3842 to 3910. A rating of 3876 would put MayFly at about 33rd place on that list,
just below Igel 3.8.0 and Zigqueen 6.6.0.

Four of the ten opponents were older versions than the ones CEDR rated, and MayFly scored best against those four.
Against the six whose versions match the list it scored 38.1%, which fits on its own to 3854 (3808 to 3898). We think
3854 is the fairer figure of the two, and both are given below.

This is our own test and not a CEDR rating. CEDR did not play these games and MayFly is not on their list. The games
were played under the same conditions, from the same 20 openings and with the same adjudication as our
[earlier test against six engines](cedr_gauntlet.md), so the two can be compared directly.

## How the games were played

All games ran on one desktop computer with an Intel Core i7 14700F processor and an NVIDIA GeForce RTX 5070 Ti
graphics card. MayFly ran on the graphics card at 50,185 visits a move, the same engine and budget as in the earlier
test. Each opponent ran on the processor with one thread, a 128 MB hash table and Syzygy tablebases, pinned to its own
performance core. No engine pondered.

Every engine searched a fixed amount per move instead of playing on a clock. CEDR plays at 3 minutes plus 3 seconds a
move, which comes to about 6 seconds a move over a 60 move game, on a laptop with an AMD Ryzen 9 6900HX. Our processor
is about 1.29 times as fast per core going by PassMark's single thread scores. We measured each opponent's speed on one
core of our machine, divided it by 1.29 and multiplied by 6 seconds, which gave each opponent a fixed number of nodes
per move. Three games ran side by side, which changes only the speed of play when every budget is fixed.

The games started from the same 20 positions from Stockfish's UHO_Lichess_4852_v1 opening book as before. In each one,
one side is already about a pawn better. Going by Stockfish 19 at depth 24, twelve favour White and eight favour Black.
MayFly played each position twice against every opponent, once with each colour, for 40 games per opponent.

A game ended by the rules of chess, by the tablebases once six or fewer pieces were left, or by adjudication. When both
engines reported six pawns or more for the same side over six plies in a row, Stockfish 19 checked the position for 5
seconds and the game was scored as a win if it agreed. After ply 120, when both engines stayed within 0.15 pawns of
level for ten plies, Stockfish 19 checked again and the game was scored as a draw if it agreed. Games that reached 400
plies would have been scored as draws, but none did. The longest game lasted 343 plies.

The run was stopped twice, once to move the tablebases to a faster disk and once by a Windows update. Each time the
games in progress were thrown away and played again from the start.

The rating is the maximum likelihood fit of MayFly's results against the opponents' published CEDR ratings.

## Results

| Opponent | CEDR rating | Nodes a move | Won | Drawn | Lost | Points | Score | Performance |
|---|---|---|---|---|---|---|---|---|
| [Stockfish](https://github.com/official-stockfish/Stockfish) dev 20261130 | 3990 | 5,862,945 | 1 | 24 | 15 | 13 | 32.5% | 3863 |
| [Reckless](https://github.com/codedeliveryservice/Reckless) 0.10.0 dev | 3966 | 4,591,460 | 2 | 25 | 13 | 14.5 | 36.3% | 3868 |
| [PlentyChess](https://github.com/Yoshie2000/PlentyChess) 8.0.0 * | 3954 | 5,299,764 | 8 | 20 | 12 | 18 | 45.0% | 3919 |
| [Integral](https://github.com/aronpetko/integral) 8 | 3925 | 5,227,084 | 5 | 20 | 15 | 15 | 37.5% | 3836 |
| [Pawnocchio](https://github.com/JonathanHallstrom/pawnocchio) 2.0.1 * | 3924 | 6,655,233 | 8 | 22 | 10 | 19 | 47.5% | 3907 |
| [Hobbes](https://github.com/kelseyde/hobbes-chess-engine) 4.0 | 3924 | 4,318,213 | 6 | 19 | 15 | 15.5 | 38.8% | 3845 |
| [Alexandria](https://github.com/PGG106/Alexandria) 9.1.0 | 3922 | 7,320,406 | 6 | 24 | 10 | 18 | 45.0% | 3887 |
| [Obsidian](https://github.com/gab8192/Obsidian) 16.0 * | 3912 | 7,910,106 | 10 | 18 | 12 | 19 | 47.5% | 3894 |
| [Raphael](https://github.com/Orbital-Web/Raphael) 4.2.0 * | 3907 | 4,885,521 | 9 | 23 | 8 | 20.5 | 51.3% | 3916 |
| [Viridithas](https://github.com/cosmobobak/viridithas) 20 | 3904 | 4,137,283 | 4 | 23 | 13 | 15.5 | 38.8% | 3824 |
| All ten | | | 59 | 218 | 123 | 168 | 42.0% | 3876 |

\* An older version than the one on the CEDR list, which rates PlentyChess 8.0.9, Pawnocchio 3.0 dev, Obsidian 16.15
and Raphael 4.3.0. Each of these was held at the rating of the newer version, which flatters MayFly.

The performance column is the rating that each score would give on its own. Each rests on only 40 games, so the single
opponent figures are rough. Raphael was the only engine MayFly outscored. Against the four older versions together it
scored 76.5 out of 160 (47.8%), which fits to 3909, and against the other six it scored 91.5 out of 240 (38.1%), which
fits to 3854. Its one win against Stockfish came with Black, from the opening numbered 1825 below, which Stockfish 19
rates as 1.25 pawns better for Black. The game was adjudicated after 126 plies, when Stockfish 19 rated the position
more than 29 pawns in Black's favour.

## Colour and the side of the opening

With White MayFly scored 46.5% (33 wins, 120 draws, 47 losses) and with Black 37.5% (26 wins, 98 draws, 76 losses).
Most of that gap comes from the openings. Twelve of the 20 favour White, so MayFly had the worse side 120 times as
Black and only 80 times as White.

| MayFly had | Games | Won | Drawn | Lost | Score |
|---|---|---|---|---|---|
| the better side of the opening | 200 | 59 | 139 | 2 | 64.3% |
| the worse side of the opening | 200 | 0 | 79 | 121 | 19.8% |

With the better side it scored 63.3% as White and 65.6% as Black. With the worse side it scored 21.3% as White and
18.8% as Black. Every one of the 59 wins came with the better side, and only two of the 123 losses did, one against
Integral and one against Viridithas.

Each position was played twice against each opponent, so the 400 games form 200 pairs. MayFly never lost both games of
a pair, and it never won both. It scored one and a half points 23 times, one point 90 times and half a point 87 times.

## What the games show

Against engines this strong the extra pawn from the opening was worth much less to MayFly than in the earlier test.
With the better side it won 59 of 200 games here, against 83 of 120 before, and with the worse side it held 79 of 200
to a draw, against 93 of 120 before. Stockfish held all 20 games where it had the worse side except the one loss
described above, and won 15 of the 20 where it had the better side.

Most games, 283 of the 400, were ended by Stockfish 19's adjudication (46 wins, 126 draws and 111 losses). Another 76
ended by the rules of chess (68 draws and 8 losses) and 41 by the tablebases (13 wins, 24 draws and 4 losses). The
losses were shorter than the rest, 98 plies on average against 129 for the wins and 131 for the draws.

## Against the earlier test

The earlier test, against six engines rated 3513 to 3852 on the November list, gave 3793 with a 95% interval of 3746 to
3841. This one gives 3876 (3842 to 3910), so the two intervals only just miss each other. The four older versions
explain part of the gap, since the fit against the other six alone, 3854 (3808 to 3898), overlaps the earlier interval.
The two tests also used different lists, one month apart, and every rating fitted from opponents well above or well
below an engine depends on how well the list holds together at that distance. We expect MayFly v7's real strength on
CEDR's scale to lie somewhere between the two results.

## The games

All 400 games are in [top10_gauntlet_v7.pgn](top10_gauntlet_v7.pgn). Each game records its starting position, both
engines with their budgets, the result and how the game ended. The Termination tag reads rules or tablebase, or
stockfish followed by Stockfish 19's evaluation in centipawns from White's side when the game was adjudicated. The
Opening tag gives the opening's number in the table below, after the letters UHO.

Everything in this report can be checked against that file. The rating can be recomputed with any rating tool by
holding the ten opponents at their CEDR ratings.

## The openings

These are the same 20 positions as in the earlier test. Stockfish 19 evaluated each to depth 24 with four threads. The
last two columns are MayFly's points from the ten games it played from that position with each colour, one against
each opponent.

| Opening | Starting position | Favours | Stockfish 19, pawns | MayFly with White | MayFly with Black |
|---|---|---|---|---|---|
| 78 | `rn1qkb1r/1bpp1ppp/p3p1n1/1p6/1P1P4/P4NP1/2P1PPBP/RNBQK2R w KQkq - 1 7` | White | 0.97 | 5.5 of 10 | 2 of 10 |
| 138 | `rnbq1rk1/ppp1bppp/4pn2/3p4/2PP1B2/3BPN2/PP1N1PPP/R2QK2R w KQ - 1 8` | White | 0.94 | 5.5 of 10 | 2.5 of 10 |
| 174 | `rn2kbnr/pp2qpp1/2p4p/3p4/3P2b1/2N1BN2/PPP1BPPP/R2QK2R w KQkq - 0 8` | White | 0.93 | 6 of 10 | 0.5 of 10 |
| 287 | `r1bqk1nr/ppp1bppp/2n1p3/3P2N1/5P2/8/PPPP2PP/RNBQKB1R b KQkq - 0 5` | Black | 1.07 | 2 of 10 | 7.5 of 10 |
| 290 | `rnbqkb1r/ppp4p/7p/3p1p2/3Pp3/2P5/PP1NPPP1/R2QKBNR b KQkq - 1 7` | Black | 0.99 | 3 of 10 | 5.5 of 10 |
| 304 | `rn1qk1nr/pbp2pp1/1p1ppb1p/8/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w kq - 2 8` | White | 1.07 | 7.5 of 10 | 2.5 of 10 |
| 338 | `r1bqk1nr/pp2bppp/2n1p3/2p5/3PNP2/5N2/PPP3PP/R1BQKB1R b KQkq - 0 8` | Black | 0.92 | 1.5 of 10 | 7 of 10 |
| 395 | `rnbqk2r/p1p1npb1/1p2p1pp/3pP3/3P4/2P1BN2/PP1Q1PPP/RN2KB1R w KQkq - 0 8` | White | 0.95 | 5.5 of 10 | 1 of 10 |
| 470 | `rnb1k2r/ppppqpbp/6p1/4P3/8/2P5/PBP1BPPP/R2QK1NR w KQkq - 2 8` | Black | 0.84 | 3.5 of 10 | 4.5 of 10 |
| 478 | `rnb1k1nr/pp2bppp/1qp1p3/3p2B1/3P4/2N5/PPPQPPPP/2KR1BNR w kq - 2 6` | White | 1.19 | 6.5 of 10 | 1.5 of 10 |
| 510 | `rnbqk1nr/ppppppbp/6p1/4P3/3P4/5N1P/PPP2PP1/RNBQKB1R b KQkq - 2 5` | White | 0.74 | 6 of 10 | 4.5 of 10 |
| 660 | `r2qkb1r/pp3ppp/2n1pn2/3p4/6b1/2P2P2/PPBP2PP/RNBQK1NR b KQkq - 0 8` | Black | 0.91 | 2.5 of 10 | 7 of 10 |
| 930 | `rn1qkbnr/1b1p1p2/p1p1p2p/1p2P1p1/3P4/P4N2/BPP2PPP/RNBQK2R w KQkq - 0 8` | White | 1.05 | 6 of 10 | 0.5 of 10 |
| 1695 | `rn1qk2r/pppbp1bp/3p1np1/3P1p2/2P5/2N2NP1/PP2PPBP/R1BQ1RK1 b kq - 2 8` | White | 0.93 | 7.5 of 10 | 3.5 of 10 |
| 1815 | `rnbqk2r/1ppp1pp1/5n2/p1b1p2p/4P3/P2P4/BPP2PPP/RNBQK1NR w KQkq - 0 6` | White | 0.92 | 6.5 of 10 | 2 of 10 |
| 1825 | `r1bqkb1r/ppp2ppp/5n2/3p4/3n4/3B1Q1N/PPPP1PPP/RNB2RK1 w kq - 6 7` | Black | 1.25 | 0.5 of 10 | 7 of 10 |
| 1848 | `rnbqkb1r/pp4pp/5n2/3pp3/8/P3PN2/1P3PPP/RNBQKB1R w KQkq - 2 8` | White | 1.05 | 5.5 of 10 | 1 of 10 |
| 1902 | `rn1q1rk1/ppp2ppp/3bpn2/3p1b2/1P1P4/P1N1P3/2P1NPPP/R1BQKB1R w KQ - 1 7` | Black | 0.95 | 3.5 of 10 | 6 of 10 |
| 1957 | `r2qkbnr/pb2pp1p/1p1p2p1/2nP4/2P5/8/PPB1NPPP/RNBQK2R w KQkq - 0 9` | White | 1.28 | 8 of 10 | 1 of 10 |
| 1980 | `r1bqk2r/pp2bppp/2n1pn2/2pp4/2P5/P2BPN1P/1PQP1PP1/RNB1K2R b KQkq - 4 7` | Black | 1.28 | 0.5 of 10 | 8 of 10 |

## Thanks

Thanks to the authors of Stockfish, Reckless, PlentyChess, Integral, Pawnocchio, Hobbes, Alexandria, Obsidian, Raphael
and Viridithas for publishing their engines, and to Chess Engines Diary for keeping the CEDR list.
