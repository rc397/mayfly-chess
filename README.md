# MayFly and Midge

Two chess engines, both written from scratch by us.

| Folder | Engine | What it is |
|---|---|---|
| [mayfly](mayfly) | MayFly | A transformer network of about 146 million parameters, searched with a batched PUCT tree on the GPU. It plays on Lichess. |
| [midge](midge) | Midge | A small, fast engine with an NNUE network, written in C++. It runs on the CPU. |

Each folder has its own README with results, building instructions and how to play.

**[Contributors and how to help train MayFly](https://rc397.github.io/mayfly-chess/)**

## Latest results

### MayFly v7

MayFly v7 is the current release ([download](https://github.com/rc397/mayfly-chess/releases/latest)). In 240 games
against six open source engines from the CEDR rating list, played on our own computer at fixed budgets matched to
CEDR's conditions, it won 86, drew 129 and lost 25 (62.7%). That is 3793 on CEDR's scale with a 95% interval of 3746
to 3841, which would put it at about 47th on the list of 1 November 2026. This is our own test and not a CEDR rating.

| Opponent | CEDR rating | MayFly's score |
|---|---|---|
| Leorik 3.2.1 | 3513 | 76.3% |
| Marvin 6.3.0 | 3534 | 75.0% |
| Clarity 8.0.0 | 3701 | 62.5% |
| Avalanche 5.0.0 | 3730 | 58.8% |
| Renegade 1.3.1 | 3807 | 55.0% |
| Berserk 14 | 3852 | 48.8% |

The [report](mayfly/docs/cedr_gauntlet.md) has the conditions, the openings and all 240 games. MayFly's other
results are in its [README](mayfly/README.md#results).

### Midge 0.2 (partially discontinued [burnout and also i'd rather focus on a solo engine])

Midge 0.2 is the first version of Midge, and its full source is in [midge](midge). Against Critter 1.6a at 180 s + 3 s
with one thread each, it won 75, drew 21 and lost 4 of 100 games (85.5%). That puts it about 308 Elo above Critter,
with a 95% interval of 243 to 397. The [Midge README](midge/README.md) has its results, its speed and what was tested,
and [CHANGES.md](midge/CHANGES.md) lists what changed.

## Acknowledgements

MayFly's training is supported by an AI Builder Grant from [CloudRift](https://cloudrift.ai), which provides GPU
cloud compute.

## License

Both engines are released under the GNU General Public License version 3. See [LICENSE](LICENSE).
